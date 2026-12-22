"""Run one verified selection or evaluation on a native GPU worker."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import cloud_best_validation as validation
from cloud_publish_eval import publish
from study_arms import ORIGINAL


FINAL = "final-eval-full350-a2"
WHARTON_SOURCE = "pipeline-source-full350-eval-cap32"
FINRATE_SOURCE = "pipeline-source-full350-a2-finrate"
OPERATIONS = Path(__file__).resolve().parents[1].name
ARMS = ("a2-7b", "m2-7b", "m2-3b", "m2-14b", "b3-7b", "a2-14b", "a1-7b")
SCALING = ARMS[:5]
BASELINES = ("b2a", "b2b", "b2-single", "base-7b-ledger", "base-7b", "b1-32b-cot", "b1-32b-ledger")
TRANSFERS = (*SCALING, "b2a", "base-7b")
STYLES = {"b3-7b": "free_cot", "b1-32b-cot": "free_cot", "base-7b": "free_cot", "b2-single": "single"}
TATQA = "data/external/TAT-QA/870accc41953dcde885aabeb963d94aabdc0fbc3/tatqa_dataset_test_gold.json"


def verified_sources(run, names):
    for name in names:
        folder = run / name
        subprocess.run(["sha256sum", "-c", str(folder.with_suffix(".SHA256SUMS")), "--quiet"],
                       cwd=folder, check=True)


def verified_gate(run):
    directory = run / FINAL
    gate = validation.read(directory / "bestval-lock.json")
    if set(gate["arms"]) != set(ARMS):
        raise ValueError("Incomplete Best-Val freeze")
    for arm, digest in gate["arms"].items():
        path = validation.output_dir(run, arm) / "selected.json"
        if validation.digest(path) != digest:
            raise ValueError(f"Frozen checkpoint selection changed: {arm}")
    return gate


def model_and_adapter(run, arm):
    if arm in ARMS:
        return str(validation.selected_model(run, arm)), []
    size = 32 if arm.startswith("b1-32b") else 7
    model = validation.read(run / "preflight" / f"qwen-{size}b.json")["path"]
    adapter = run / "checkpoints" / arm / "final"
    if arm in {"b2a", "b2b", "b2-single"}:
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            if not (adapter / name).is_file():
                raise FileNotFoundError(adapter / name)
        return model, ["--adapter", str(adapter)]
    return model, []


def command(run, source, module, *arguments):
    directory = run / source
    environment = dict(os.environ, PYTHONPATH=str(directory), HF_HUB_OFFLINE="1",
                       TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1")
    subprocess.run([sys.executable, "-B", "-m", module, *map(str, arguments)],
                   cwd=directory, env=environment, check=True)


def wharton(run, final, stage, arm, attempt, workers, model, adapter, *, scaling):
    style = STYLES.get(arm, "ledger")
    cohort = "free_cot" if style == "free_cot" else "ledger_pot"
    args = ["--model", model, "--style", style, "--input", run / "phase1/verl_etr" / f"{cohort}_test.parquet",
            "--output", stage / f"{arm}.json", *adapter]
    if scaling:
        command(run, WHARTON_SOURCE, "src.parallel_ipac", *args, "--workers", workers, "--attempt", attempt,
                "--shards", final / "ipac-shards" / arm)
    else:
        command(run, WHARTON_SOURCE, "src.eval_main", *args, "--tp", 1)
    return [f"{arm}.json", f"{arm}.predictions.jsonl"]


def transfer(run, stage, arm, model, adapter):
    cohort = run / "external/finrate-tracking-v1"
    subprocess.run(["sha256sum", "-c", str(cohort / "gpu-a1/cohort.SHA256SUMS"), "--quiet"], check=True)
    (stage / "finrate-tracking-v1").mkdir()
    args = ["--model", model, *adapter]
    command(run, WHARTON_SOURCE, "src.eval_external_tatqa", *args, "--tp", 1,
            "--input", run.parents[1] / TATQA, "--output", stage / f"tatqa-{arm}.json")
    command(run, FINRATE_SOURCE, "src.finrate_tracking", "evaluate", *args, "--cohort", cohort / "cohort.json",
            "--output", stage / "finrate-tracking-v1" / f"{arm}.json")
    return [f"{prefix}{extension}" for prefix in (f"tatqa-{arm}", f"finrate-tracking-v1/{arm}")
            for extension in (".json", ".predictions.json")]


def task_files(action, arm):
    if action == "transfer":
        names = [f"{p}{suffix}" for p in (f"tatqa-{arm}", f"finrate-tracking-v1/{arm}")
                 for suffix in (".json", ".predictions.json")]
    else:
        names = [f"{arm}.json", f"{arm}.predictions.jsonl"]
    if arm in ARMS:
        suffix = "checkpoint" if action == "step250" else "checkpoint-selection"
        names.append(f"{arm}.{suffix}.json")
    return names


def run_task(run, action, arm, attempt, workers):
    final = run / FINAL
    names = task_files(action, arm)
    canonical = final / ("step250" if action == "step250" else "eval")
    attempts = final / "attempts" / action / arm
    attempts.mkdir(parents=True, exist_ok=True)
    with (attempts / "publish.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verified_gate(run)
        ready = next((p.parent for p in sorted(attempts.glob("a*/ready-to-publish.json"))), None)
        if ready:
            publish(ready, canonical, names, reuse=True)
            return
        stage = attempts / attempt
        stage.mkdir()
        if action == "step250":
            files = validation.checkpoint_files(run, arm, 250)
            with TemporaryDirectory(prefix="checkpoint-", dir=stage) as temporary:
                folder = Path(temporary) / "model"
                validation.boot_model(run, arm, 250, folder)
                wharton(run, final, stage, arm, attempt, workers, str(folder), [], scaling=False)
            if validation.checkpoint_files(run, arm, 250) != files:
                raise ValueError(f"Step 250 changed for {arm}")
            validation.write(stage / f"{arm}.checkpoint.json", {"step": 250, "arm": arm, "files": files})
        else:
            model, adapter = model_and_adapter(run, arm)
            if action == "transfer":
                transfer(run, stage, arm, model, adapter)
            else:
                wharton(run, final, stage, arm, attempt, workers, model, adapter, scaling=arm in SCALING)
            if arm in ARMS:
                selection = validation.output_dir(run, arm) / "selected.json"
                shutil.copy2(selection, stage / f"{arm}.checkpoint-selection.json")
                verified_gate(run)
        publish(stage, canonical, names, reuse=False)


def select(run, arm, workers):
    directory = validation.output_dir(run, arm)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "rank.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.environ["PYTHONPATH"] = str(run / WHARTON_SOURCE)
        validation.validate_arm(run, arm, workers)
        validation.selected_model(run, arm)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("action", choices=("select", "wharton", "transfer", "step250"))
    parser.add_argument("arm")
    parser.add_argument("attempt")
    parser.add_argument("workers", type=int, choices=(1, 2, 4))
    args = parser.parse_args()
    allowed = {"select": ARMS, "wharton": (*ARMS, *BASELINES), "transfer": TRANSFERS, "step250": tuple(ORIGINAL)}
    if args.arm not in allowed[args.action] or not re.fullmatch(r"a[1-9][0-9]*", args.attempt):
        parser.error("Unsupported arm or attempt")
    run = args.run.resolve(strict=True)
    verified_sources(run, (OPERATIONS, WHARTON_SOURCE, FINRATE_SOURCE))
    devices = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).splitlines()
    if len(devices) != args.workers or any("H200" not in model for model in devices):
        raise ValueError(f"Expected {args.workers} dedicated H200 devices")
    os.environ.update(FINCONSERVE_BESTVAL_SCOPE="full", FINCONSERVE_VAL_GPUS=str(args.workers),
                      HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2",
                      OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    if args.action == "select":
        select(run, args.arm, args.workers)
    else:
        run_task(run, args.action, args.arm, args.attempt, args.workers)


if __name__ == "__main__":
    main()
