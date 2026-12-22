"""Run ledger/IPAC evaluation in independent two-GPU processes with durable batches."""
import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import pyarrow.parquet as pq

from src.eval_main import N_SAMPLES, SLICES, cluster_metrics, evaluate_batch

BATCH_SIZE = 16
TP = 1
METHODS = {"greedy", *(f"{method}_{count}" for count in N_SAMPLES for method in ("majority", "ipac"))}


def task_batches(source):
    for batch in pq.ParquetFile(source).iter_batches(batch_size=BATCH_SIZE):
        yield batch.to_pylist()


def batch_trace(shards, index):
    return shards / "batches" / f"batch-{index:05}.jsonl"


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def evaluation_contract(args):
    model = Path(args.model).resolve(strict=True)
    files = {}
    for path in sorted(model.iterdir()):
        if path.is_file():
            info = path.stat()
            files[path.name] = [info.st_size, info.st_mtime_ns]
    if not files:
        raise ValueError(f"No model files at {model}")
    sources = {name: file_sha256(Path(__file__).with_name(name)) for name in
               ("parallel_ipac.py", "eval_main.py", "eval_ipac_bootstrap.py", "ledger_reward.py")}
    return {"schema": 3, "max_tokens": 2048, "style": args.style, "model": str(model), "model_files": files,
            "source_sha256": sources,
            "input_sha256": file_sha256(args.input), "workers": args.workers, "batch_size": BATCH_SIZE,
            "tensor_parallel_size": TP, "samples": 32, "temperature": 0.7, "top_p": 0.95, "seed": 42}


def make_engine(model):
    from vllm import LLM, SamplingParams

    llm = LLM(model=model, tensor_parallel_size=TP, dtype="bfloat16", max_model_len=8192,
              enable_lora=False, max_lora_rank=32)
    params = {
        "greedy": SamplingParams(temperature=0, max_tokens=2048),
        "samples": SamplingParams(n=32, temperature=0.7, top_p=0.95, max_tokens=2048, seed=42),
    }
    return llm, params


def check_record(row, item):
    expected = item["extra_info"]
    slices = [name for name in SLICES if expected[f"slice_{name}"]]
    if (row["pair_id"] != expected["pair_id"] or row["cik"] != expected["cik"]
            or row["slices"] != slices):
        raise ValueError(f"Misaligned evaluation record for {expected['pair_id']}")
    if (len(row["rollouts"]) != 32 or set(row["scores"]) != METHODS
            or len(row["greedy_generations"]) != 1 or len(row["rollout_generations"]) != 32):
        raise ValueError(f"Incomplete evaluations for {row['pair_id']}")


def read_batch(path, batch):
    with path.open() as stream:
        for item in batch:
            line = stream.readline()
            if not line:
                raise ValueError(f"Incomplete batch {path}")
            row = json.loads(line)
            check_record(row, item)
            yield row, line
        if stream.readline():
            raise ValueError(f"Extra predictions after the end of {path}")


def publish_output(partial, target):
    try:
        os.link(partial, target)
    except FileExistsError:
        if file_sha256(partial) != file_sha256(target):
            raise ValueError(f"Existing evaluation output differs from the replay at {target}") from None
    partial.unlink()


def run_shard(args):
    attempt = args.shards / "attempts" / args.attempt
    engine = None
    written = 0
    for index, batch in enumerate(task_batches(args.input)):
        if index % args.workers != args.rank:
            continue
        target = batch_trace(args.shards, index)
        if target.is_file():
            for _ in read_batch(target, batch):
                pass
            continue
        if engine is None:
            engine = make_engine(args.model)
        llm, params = engine
        rows = [(row, json.loads(row["reward_model"]["ground_truth"])) for row in batch]
        results = list(evaluate_batch(rows, llm, params, args.style, True, None, {}))
        if len(results) != len(batch):
            raise ValueError(f"Expected {len(batch)} evaluations in batch {index}, got {len(results)}")
        temp = attempt / f"{target.name}.partial"
        with temp.open("x") as output:
            for result, item in zip(results, batch):
                check_record(result, item)
                output.write(json.dumps(result, ensure_ascii=False) + "\n")
            output.flush()
            os.fsync(output.fileno())
        os.link(temp, target)
        temp.unlink()
        written += len(batch)
        print(f"Shard {args.rank} saved batch {index} ({written} new pairs)", flush=True)


def assemble(source, shards, output, attempt):
    metrics = {name: [] for name in sorted(METHODS)}
    trace = output.with_suffix(".predictions.jsonl")
    partial = trace.with_name(f".{trace.name}.{attempt}.partial")
    expected_batches = set()
    with partial.open("x") as combined:
        for index, batch in enumerate(task_batches(source)):
            path = batch_trace(shards, index)
            expected_batches.add(path)
            for row, line in read_batch(path, batch):
                for method, scores in row["scores"].items():
                    metrics[method].append({"cik": row["cik"], "slices": row["slices"], "scores": scores})
                combined.write(line)
        combined.flush()
        os.fsync(combined.fileno())
    if set((shards / "batches").glob("batch-*.jsonl")) != expected_batches or not expected_batches:
        raise ValueError("Durable evaluation batches differ from the frozen dataset coverage")
    summary = {method: {scope: cluster_metrics([
        record for record in records if scope == "overall" or scope in record["slices"]
    ]) for scope in ("overall", *SLICES)} for method, records in metrics.items()}
    temporary_summary = output.with_name(f".{output.name}.{attempt}.partial")
    with temporary_summary.open("x") as handle:
        json.dump(summary, handle, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    publish_output(partial, trace)
    publish_output(temporary_summary, output)


def visible_devices():
    value = os.environ.get("CUDA_VISIBLE_DEVICES")
    if value:
        devices = [item.strip() for item in value.split(",")]
        # The pinned vLLM runtime converts these identifiers to integer ordinals.
        if any(not item.isdecimal() for item in devices):
            raise ValueError("vLLM 0.11.0 needs numeric CUDA_VISIBLE_DEVICES ordinals")
        return devices
    import torch

    return [str(index) for index in range(torch.cuda.device_count())]


def run_workers(args, cards, attempt):
    children = []
    with ExitStack() as stack:
        try:
            for rank in range(args.workers):
                log = stack.enter_context((attempt / f"rank-{rank:02}.log").open("x"))
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(cards[TP * rank:TP * (rank + 1)]),
                           PYTHONUNBUFFERED="1")
                command = [sys.executable, "-m", "src.parallel_ipac", *sys.argv[1:], "--rank", str(rank)]
                children.append(subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT))
            while any(child.poll() is None for child in children):
                for rank, child in enumerate(children):
                    if child.returncode not in (None, 0):
                        raise RuntimeError(f"Evaluation rank {rank} exited {child.returncode}")
                time.sleep(1)
            for rank, child in enumerate(children):
                if child.returncode:
                    raise RuntimeError(f"Evaluation rank {rank} exited {child.returncode}")
        finally:
            for child in children:
                if child.poll() is None:
                    child.terminate()
            for child in children:
                child.wait()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--style", choices=("ledger", "free_cot"), default="ledger")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shards", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--attempt", default="a1")
    parser.add_argument("--rank", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,31}", args.attempt):
        parser.error("Invalid evaluation attempt name")
    if args.rank is not None:
        if not 0 <= args.rank < args.workers:
            parser.error("Invalid rank")
        run_shard(args)
        return
    args.shards.mkdir(parents=True, exist_ok=True)
    with (args.shards / "workers.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cards = visible_devices()
        if len(cards) < TP * args.workers or len(set(cards)) != len(cards):
            parser.error(f"Expected {TP * args.workers} distinct visible GPUs")
        contract = evaluation_contract(args)
        stamp = args.shards / "contract.json"
        attempt = args.shards / "attempts" / args.attempt
        attempt.mkdir(parents=True, exist_ok=False)
        if stamp.exists():
            if json.loads(stamp.read_text()) != contract:
                raise ValueError("Stored IPAC batches belong to a different evaluation contract")
        else:
            if (args.shards / "batches").exists():
                raise ValueError("Existing IPAC batches lack a matching evaluation contract")
            temporary = attempt / "contract.partial"
            temporary.write_text(json.dumps(contract, indent=2) + "\n")
            temporary.rename(stamp)
        (args.shards / "batches").mkdir(exist_ok=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        run_workers(args, cards, attempt)
        assemble(args.input, args.shards, args.output, args.attempt)


if __name__ == "__main__":
    main()
