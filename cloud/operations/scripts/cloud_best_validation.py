"""Rank saved RL checkpoints on frozen validation rows before releasing holdout evaluation."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from cloud_export_checkpoint import EXPORT_RECORD, FINAL_STEP, exported_model, merge


WORLDS = {"b3-7b": 8, "m1-7b": 8, "a1-7b": 8, "a2-7b": 8,
          "m2-3b": 8, "m2-7b": 8, "m2-14b": 16, "a2-14b": 16}
PROTOCOL = "validation-greedy-2048-top2-acvr-v1"
REPLAY_PROTOCOL = "online-validation-greedy-1024-v1"
DIAGNOSTIC_STEPS = (150, 200)
VALIDATION_TOKENS = 2048
VALIDATION_ROWS = 2371
ONLINE_VALIDATION_ROWS = 2370


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    tmp = path.with_suffix(".partial")
    with tmp.open("w") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def cohort(run, arm):
    name = "free_cot" if arm == "b3-7b" else "ledger_pot"
    return run / "phase1/verl_etr" / f"{name}_val.parquet"


def output_dir(run, arm):
    return run / "final-eval-full350-a2/best-validation" / arm


def window_path(run, arm):
    return run / "control/convergence-windows" / f"{arm}.json"


def selection_window(run, arm):
    path = window_path(run, arm)
    if os.environ.get("FINCONSERVE_BESTVAL_SCOPE") == "full" or not path.is_file():
        root = run / "checkpoints" / arm
        if (root / "latest_checkpointed_iteration.txt").read_text().strip() != str(FINAL_STEP):
            raise ValueError(f"{arm} needs a frozen validation window or step {FINAL_STEP}")
        steps = sorted(int(directory.name.rsplit("_", 1)[1]) for directory in root.glob("global_step_*"))
        if arm in {"b3-7b", "m2-3b", "a2-7b", "m2-7b"}:
            steps = [step for step in steps if step % 10 == 0]
        if not steps or steps[-1] != FINAL_STEP:
            raise ValueError(f"Final checkpoint absent for {arm}")
        return steps, None
    data = read(path)
    steps = data["candidates"]
    if (data["arm"] != arm or not steps or steps != sorted(set(steps))
            or not 0 < steps[0] <= steps[-1] <= FINAL_STEP):
        raise ValueError(f"Invalid convergence checkpoint window for {arm}")
    return steps, digest(path)


def candidates(run, arm):
    steps, _ = selection_window(run, arm)
    return {step: checkpoint_files(run, arm, step) for step in steps}


def checkpoint_world(run, arm, step):
    if arm == "m1-7b" and step > 170:
        return 32
    return WORLDS[arm]


def checkpoint_files(run, arm, step):
    sys.path.insert(0, str(run / "pipeline-training-ledger-v1"))
    from cloud_training_ledger import read_checkpoint

    root = run / "checkpoints" / arm
    directory = root / f"global_step_{step}"
    evidence = read_checkpoint(root, step, checkpoint_world(run, arm, step))
    return {name: [length, (directory / name).stat().st_mtime_ns]
            for name, length in evidence["archive_sizes"].items()}


def checkpoint_actor(run, arm, step):
    return run / "checkpoints" / arm / f"global_step_{step}/actor"


def boot_model(run, arm, step, target):
    actor = checkpoint_actor(run, arm, step)
    world = checkpoint_world(run, arm, step)
    record = merge(actor, run / "preflight/verl-upstream", world, target)
    record.update(step=step, probe_only=False)
    write(target / EXPORT_RECORD, record)
    exported_model(target, actor, world)


def evaluate_candidate(run, arm, step, identity, path, *, replay_only=False, cached_replay=None):
    import pyarrow.parquet as pq
    from vllm import LLM, SamplingParams
    from src.eval_main import generation_info, ledger_inputs, score
    from src.ledger_reward import compute_score, evaluate_free_cot_output, execute_ledger_kernel

    os.environ["FINCONSERVE_REWARD_MODE"] = "finconserve_full"
    with TemporaryDirectory(prefix=f"step-{step}-", dir=path.parent) as directory:
        model = Path(directory) / "model"
        boot_model(run, arm, step, model)
        llm = LLM(model=str(model), tensor_parallel_size=1, dtype="bfloat16", max_model_len=8192,
                  gpu_memory_utilization=0.8, generation_config="vllm")
        tokenizer = llm.get_tokenizer()
        rows = pq.read_table(cohort(run, arm), columns=["prompt", "data_source", "reward_model", "extra_info"]).to_pylist()
        pairs = [(tokenizer.apply_chat_template(row["prompt"], tokenize=True, return_dict=False, add_generation_prompt=True), row,
                  json.loads(row["reward_model"]["ground_truth"])) for row in rows]
        if len(pairs) != VALIDATION_ROWS or len({gt["pair_id"] for _, _, gt in pairs}) != len(pairs):
            raise ValueError(f"Unexpected validation cohort size or duplicate pair for {arm}")
        if max(len(ids) for ids, _, _ in pairs) + VALIDATION_TOKENS > 8192:
            raise ValueError(f"Overlength validation sample for {arm}")

        def generate(batch, limit):
            prompts = [{"prompt_token_ids": ids} for ids, _, _ in batch]
            outputs = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=limit), use_tqdm=False)
            if len(outputs) != len(batch) or any(out.prompt_token_ids != ids for (ids, _, _), out in zip(batch, outputs)):
                raise ValueError("Validation generation changed sample identity or order")
            return [out.outputs[0] for out in outputs]

        result = {"identity": identity}
        if not replay_only:
            scores = []
            generations = []
            for (_, _, truth), out in zip(pairs, generate(pairs, VALIDATION_TOKENS), strict=True):
                generations.append({"pair_id": truth["pair_id"], **generation_info(out)})
                if arm == "b3-7b":
                    parsed = evaluate_free_cot_output(out.text, truth["allowed_categories"], truth["headline_delta_pp"])
                else:
                    parsed = execute_ledger_kernel(out.text, *ledger_inputs(truth))
                scores.append(score(parsed, truth))
            values = [sum(items) for items in zip(*scores)]
            if any(not math.isfinite(x) for x in values):
                raise ValueError("Nonfinite validation metric")
            totals = dict(zip(("top2_em", "mae_pp", "acvr", "evidence_f1"), values))
            result.update(pairs=len(scores), top2_hits=int(values[0]), acvr_violations=int(values[2]),
                          generations=generations,
                          metrics={key: value / len(scores) for key, value in totals.items()})

        if cached_replay is not None:
            result["online_replay"] = cached_replay
        elif replay_only and arm == "m2-7b" and step in DIAGNOSTIC_STEPS:
            admitted = [pair for pair in pairs if len(pair[0]) <= 1536]
            if len(admitted) != ONLINE_VALIDATION_ROWS:
                raise ValueError("Replay does not match the number of samples admitted by online validation")
            replay = []
            for (_, row, truth), out in zip(admitted, generate(admitted, 1024)):
                parsed = execute_ledger_kernel(out.text, *ledger_inputs(truth))
                online = compute_score(row["data_source"], out.text, truth, row["extra_info"])
                components = {key: abs(parsed["factor_deltas"][key] - target)
                              for key, target in truth["gt_factor_deltas"].items()}
                replay.append({"pair_id": truth["pair_id"], "cik": truth["cik"],
                               "valid": bool(parsed["valid_format"]), "finish_reason": out.finish_reason,
                               "top2_em": online["top2_em"], "mae_pp": online["mae_pp"],
                               "vector_mae_pp": sum(components.values()) / len(components),
                               "high_cancellation": row["extra_info"]["slice_high_cancellation"],
                               "gt": truth["gt_factor_deltas"], "prediction": parsed["factor_deltas"]})
            result["online_replay"] = replay
    write(path, result)


def analyze_replay(earlier, later, online):
    old = {row["pair_id"]: row for row in earlier}
    new = {row["pair_id"]: row for row in later}
    if not old or len(old) != len(earlier) or len(new) != len(later) or old.keys() != new.keys():
        raise ValueError("Validation replay pairs do not align")
    paired = []
    for key in old:
        a, b = old[key], new[key]
        if any(a[field] != b[field] for field in ("cik", "gt", "high_cancellation")):
            raise ValueError(f"Replay reference changed: {key}")
        paired.append((b["mae_pp"] - a["mae_pp"], key))
    paired.sort(reverse=True)
    n = len(paired)
    aggregate = sum(delta for delta, _ in paired) / n
    old_mean = sum(row["mae_pp"] for row in earlier) / n
    new_mean = sum(row["mae_pp"] for row in later) / n
    vector_delta = sum(new[k]["vector_mae_pp"] - old[k]["vector_mae_pp"] for k in old) / n
    lost_valid = [key for key in old if old[key]["valid"] and not new[key]["valid"]]
    gained_valid = [key for key in old if not old[key]["valid"] and new[key]["valid"]]
    high = [delta for delta, k in paired if old[k]["high_cancellation"]]
    counts = sorted({1, 5, 10, math.ceil(n / 100)})
    tail = {}
    for count in counts:
        positive = [delta for delta, _ in paired[:min(count, n - 1)] if delta > 0]
        boost = sum(positive)
        tail[str(count)] = {"positive_count": len(positive), "contribution_pp": boost / n,
                            "net_share": boost / (n * aggregate) if aggregate > 0 else None,
                            "mean_delta_without_tail_pp": (aggregate * n - boost) / (n - len(positive))}
    return {"pairs": n, "online_log_mae_pp": online, "replay_mae_pp": [old_mean, new_mean],
            "replay_delta_pp": aggregate, "vector_delta_pp": vector_delta,
            "counts": {"worse": sum(delta > 0 for delta, _ in paired),
                       "improved": sum(delta < 0 for delta, _ in paired),
                       "top2_wrong_newly": sum(old[key]["top2_em"] > new[key]["top2_em"] for key in old),
                       "top2_correct_newly": sum(old[key]["top2_em"] < new[key]["top2_em"] for key in old),
                       "length_stop_150": sum(row["finish_reason"] == "length" for row in earlier),
                       "length_stop_200": sum(row["finish_reason"] == "length" for row in later),
                       "new_invalid": len(lost_valid), "now_valid": len(gained_valid)},
            "format_switch_contribution_pp": sum(new[k]["mae_pp"] - old[k]["mae_pp"] for k in lost_valid + gained_valid) / n,
            "high_cancellation": {"pairs": len(high), "mean_delta_pp": sum(high) / len(high) if high else None},
            "positive_tail": tail, "largest_increases": [
                {"delta_pp": delta, "step_150": old[key], "step_200": new[key]} for delta, key in paired[:10] if delta > 0]}


def logged_maes(run):
    record = read(Path(__file__).with_name("m2-online-mae.json"))
    lines = Path(record["log"]).read_bytes().splitlines()
    values = []
    for step in DIAGNOSTIC_STEPS:
        metric = record["steps"][str(step)]
        line = lines[metric["line"] - 1]
        if hashlib.sha256(line).hexdigest() != metric["line_sha256"]:
            raise ValueError(f"M2-7B online validation evidence changed at step {step}")
        values.append(metric["mae_pp"])
    return values


def rank_key(row):
    return -row["top2_hits"], row["acvr_violations"], row["identity"]["step"]


def early_replay_dir(run):
    return run / "final-eval-2048/preflight/m2-7b-mae-replay"


def replay_identity(run, step, files):
    return {"protocol": REPLAY_PROTOCOL, "arm": "m2-7b", "step": step,
            "validation_sha256": digest(cohort(run, "m2-7b")),
            "validation_program_sha256": digest(Path(__file__)), "checkpoint_files": files,
            "eval_source_sha256": digest(run / "pipeline-source-final-eval-2048.SHA256SUMS")}


def read_replay(path, identity):
    if not path.is_file():
        return None
    try:
        row = read(path)
        trace = row["online_replay"]
    except (OSError, KeyError, TypeError, ValueError):
        return None
    if row.get("identity") != identity or not isinstance(trace, list) or len(trace) != ONLINE_VALIDATION_ROWS:
        return None
    return trace


def early_replay(run):
    directory = early_replay_dir(run)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "replay.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run_early_replay(run, directory)


def run_early_replay(run, directory):
    signed = read(Path(__file__).with_name("validation-inputs.json"))
    file = cohort(run, "m2-7b")
    if signed[file.name] != digest(file):
        raise ValueError("Frozen validation input changed")
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(",")
    if len(devices) < len(DIAGNOSTIC_STEPS):
        raise ValueError("Parallel replay requires two GPUs")

    def replay(device, step):
        files = checkpoint_files(run, "m2-7b", step)
        identity = replay_identity(run, step, files)
        path = directory / f"step-{step}.json"
        result = read_replay(path, identity)
        if result is None:
            subprocess.run([sys.executable, "-B", __file__, str(run), "m2-7b", "replay-candidate", str(step),
                            json.dumps(identity)], check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=device))
            result = read_replay(path, identity)
            if result is None:
                raise ValueError(f"Incomplete replay artifacts for step {step}")
        if checkpoint_files(run, "m2-7b", step) != files:
            raise ValueError(f"Checkpoint changed during early replay: {step}")
        return result

    with ThreadPoolExecutor(max_workers=len(DIAGNOSTIC_STEPS)) as executor:
        jobs = [executor.submit(replay, device, step) for device, step in zip(devices, DIAGNOSTIC_STEPS)]
        earlier, later = [job.result() for job in jobs]
    report = analyze_replay(earlier, later, logged_maes(run))
    write(directory / "mae-step150-vs200.json", report)
    print("Completed early validation-only MAE replay", flush=True)


def validate_arm(run, arm, workers):
    directory = output_dir(run, arm)
    directory.mkdir(parents=True, exist_ok=True)
    source_hash = digest(cohort(run, arm))
    signed = read(Path(__file__).with_name("validation-inputs.json"))
    if source_hash != signed[cohort(run, arm).name]:
        raise ValueError("Frozen validation input changed")
    _, window_sha256 = selection_window(run, arm)
    inventory = candidates(run, arm)

    def queue(gpu, steps):
        for step in steps:
            identity = {"protocol": PROTOCOL, "arm": arm, "step": step, "validation_sha256": source_hash,
                        "checkpoint_window_sha256": window_sha256,
                        "validation_program_sha256": digest(Path(__file__)), "checkpoint_files": inventory[step]}
            path = directory / f"step-{step}.json"
            if not path.is_file():
                subprocess.run([sys.executable, "-B", __file__, str(run), arm, "candidate", str(step),
                                json.dumps(identity)], check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu))
            row = read(path)
            if row["identity"] != identity or row["pairs"] != VALIDATION_ROWS:
                raise ValueError(f"Stale validation result at {path}")
            print(f"{arm} step={step} EM hits={row['top2_hits']} ACVR violations={row['acvr_violations']}", flush=True)

    configured_devices = ",".join(str(i) for i in range(int(os.environ.get("FINCONSERVE_VAL_GPUS", "8"))))
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", configured_devices).split(",")
    workers = min(workers, len(devices))
    steps = sorted(inventory)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(queue, devices[i], steps[i::workers]) for i in range(workers)]
        for future in futures:
            future.result()
    if candidates(run, arm) != inventory or selection_window(run, arm)[1] != window_sha256:
        raise ValueError("Checkpoint inventory changed during validation")
    records = [read(directory / f"step-{step}.json") for step in steps]
    best = min(records, key=rank_key)
    best_step = best["identity"]["step"]
    actor = checkpoint_actor(run, arm, best_step)
    model = directory / "selected-model"
    if not model.exists():
        with TemporaryDirectory(prefix="selected-", dir=directory) as temporary:
            work = Path(temporary) / "model"
            boot_model(run, arm, best_step, work)
            work.rename(model)
    exported_model(model, actor, checkpoint_world(run, arm, best_step))
    if arm == "m2-7b":
        write(directory / "mae-step150-vs200.json", read(early_replay_dir(run) / "mae-step150-vs200.json"))
    write(directory / "selected.json", {
        "protocol": PROTOCOL, "arm": arm, "step": best_step, "model": str(model),
        "checkpoint_window_sha256": window_sha256,
        "validation_sha256": source_hash, "validation_metrics": best["metrics"], "validation_pairs": VALIDATION_ROWS,
        "scoreboard": [{"step": row["identity"]["step"], "metrics": row["metrics"], "top2_hits": row["top2_hits"],
                       "acvr_violations": row["acvr_violations"],
                       "result_sha256": digest(directory / f"step-{row['identity']['step']}.json")} for row in records],
        "model_export_sha256": digest(model / EXPORT_RECORD),
    })


def selected_model(run, arm):
    directory = output_dir(run, arm)
    result = read(directory / "selected.json")
    if result["protocol"] != PROTOCOL or result["arm"] != arm:
        raise ValueError(f"Unexpected best-validation selection for {arm}")
    if result["validation_sha256"] != digest(cohort(run, arm)):
        raise ValueError(f"Validation cohort changed for {arm}")
    board = result["scoreboard"]
    steps, window_sha256 = selection_window(run, arm)
    if [row["step"] for row in board] != steps or result.get("checkpoint_window_sha256") != window_sha256:
        raise ValueError("Incomplete checkpoint scoreboard")
    best = min(board, key=lambda row: (-row["top2_hits"], row["acvr_violations"], row["step"]))
    path = directory / "selected-model"
    if best["step"] != result["step"] or str(path) != result["model"] or digest(path / EXPORT_RECORD) != result["model_export_sha256"]:
        raise ValueError(f"Selection changed for {arm}")
    for row in board:
        if digest(directory / f"step-{row['step']}.json") != row["result_sha256"]:
            raise ValueError(f"Validation result changed for {arm} step {row['step']}")
    return exported_model(path, checkpoint_actor(run, arm, best["step"]), checkpoint_world(run, arm, best["step"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("arm", choices=WORLDS)
    parser.add_argument("action", choices=("rank", "candidate", "selected", "replay", "replay-candidate"))
    parser.add_argument("step", type=int, nargs="?")
    parser.add_argument("identity", nargs="?")
    args = parser.parse_args()
    run = args.run.resolve()
    if args.action == "rank":
        validate_arm(run, args.arm, workers=1 if args.arm == "m2-14b" else 4)
    elif args.action == "candidate":
        identity = json.loads(args.identity)
        cached = None
        if args.arm == "m2-7b" and args.step in DIAGNOSTIC_STEPS:
            cached = read_replay(early_replay_dir(run) / f"step-{args.step}.json",
                                 replay_identity(run, args.step, identity["checkpoint_files"]))
        evaluate_candidate(run, args.arm, args.step, identity,
                           output_dir(run, args.arm) / f"step-{args.step}.json", cached_replay=cached)
    elif args.action == "replay":
        if args.arm != "m2-7b":
            parser.error("Early MAE replay is defined for M2-7B")
        early_replay(run)
    elif args.action == "replay-candidate":
        if args.arm != "m2-7b" or args.step not in DIAGNOSTIC_STEPS:
            parser.error("Early MAE replay requires M2-7B step 150 or 200")
        evaluate_candidate(run, args.arm, args.step, json.loads(args.identity),
                           early_replay_dir(run) / f"step-{args.step}.json", replay_only=True)
    else:
        print(selected_model(run, args.arm))


if __name__ == "__main__":
    main()
