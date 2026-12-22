"""Record training milestones from exact job receipts, logs, and checkpoints."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
import time
from zipfile import BadZipFile, ZipFile


PROGRESS = re.compile(rb"Training Progress:[^\r\n]*?(\d+)/350 \[")
STEP = re.compile(rb"\bstep:(\d+) -")
VALIDATION = re.compile(rb"val-aux/pwbm_etr_reconciliation/(top2_em|acvr|mae_pp|evidence_f1)/mean@1:([^\s]+)")
OPTIMIZATION = re.compile(rb"\b(actor/grad_norm|actor/pg_loss|train/num_gen_batches|timing_s/step):([^\s]+)")


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        pending = Path(stream.name)
        try:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            pending.chmod(0o644)
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


def metrics(pattern, line, step, number):
    values = {key.decode(): float(value) for key, value in pattern.findall(line)}
    if not values:
        return None
    nonfinite = [key for key, value in values.items() if not math.isfinite(value)]
    return {"step": step, "log_line": number, "log_line_sha256": sha256(line).hexdigest(),
            "metrics": {key: values[key] if key not in nonfinite else None for key in values},
            "nonfinite_fields": nonfinite}


def read_log(path):
    raw = path.read_bytes()
    steps = PROGRESS.findall(raw)
    last_update = None
    last_validation = None
    for number, line in enumerate(raw.splitlines(), 1):
        match = STEP.search(line)
        if match is None:
            continue
        step = int(match.group(1))
        val = metrics(VALIDATION, line, step, number)
        if val and len(val["metrics"]) == 4:
            last_validation = val
        update = metrics(OPTIMIZATION, line, step, number)
        if update:
            last_update = update
    return int(steps[-1]) if steps else None, last_validation, last_update


def read_checkpoint(arm_dir, step, world_size):
    checkpoint = arm_dir / f"global_step_{step}"
    actor = checkpoint / "actor"
    if read_json(actor / "fsdp_config.json")["world_size"] != world_size:
        raise ValueError(f"Expected {world_size} FSDP ranks in {checkpoint}")
    files = [actor / f"{kind}_world_size_{world_size}_rank_{rank}.pt"
             for kind in ("model", "optim", "extra_state") for rank in range(world_size)]
    files.append(checkpoint / "data.pt")
    sizes = {}
    for path in files:
        with ZipFile(path) as archive:
            if not any(entry.endswith("/data.pkl") for entry in archive.namelist()):
                raise ValueError(f"No serialized state in {path}")
        sizes[str(path.relative_to(checkpoint))] = path.stat().st_size
    return {"step": step, "path": str(checkpoint), "world_size": world_size,
            "archive_central_directory_validated": True, "archive_sizes": sizes,
            "archive_bytes": sum(sizes.values())}


def record_arm(run, output, arm, expected, job, at):
    identity = {field: job[field] for field in ("JobId", "Uid", "QuotaGroup", "phase")}
    active_gpus = sum(int(row["GPU"]) for row in job["replicas"]
                      if row["Phase"] == "Running" and row.get("NodeName"))
    result = {"job": identity, "active_gpus": active_gpus}
    if (identity["JobId"], identity["Uid"]) != (expected["JobId"], expected["Uid"]):
        return {**result, "attention": "active job changed; verify its log binding before collecting it"}

    log = run / expected["log"]
    result["log"] = str(log)
    event_root = output / "milestones" / arm / identity["JobId"]
    try:
        step, validation, update = read_log(log)
        result.update(completed_step_from_log=step, online_validation=validation, optimization=update)
        if validation:
            path = event_root / f"validation-{validation['step']}.json"
            if not path.is_file():
                write_json(path, {"at": at, "job": identity, "log": str(log), **validation})
    except (OSError, ValueError) as error:
        result["log_error"] = str(error)

    arm_dir = run / "checkpoints" / arm
    marker = arm_dir / "latest_checkpointed_iteration.txt"
    try:
        saved = int(marker.read_text().strip())
        if not 0 < saved <= 350:
            raise ValueError(f"Unexpected checkpoint step {saved}")
        result["checkpoint_marker"] = saved
        path = event_root / f"checkpoint-{saved}.json"
        if not path.is_file():
            checkpoint = read_checkpoint(arm_dir, saved, expected["world_size"])
            write_json(path, {"at": at, "job": identity, **checkpoint})
        result["verified_checkpoint"] = str(path)
    except (OSError, ValueError, KeyError, BadZipFile) as error:
        result["checkpoint_error"] = str(error)
    return result


def capture(run, binding, output):
    status = read_json(run / "control/status.json")
    now = datetime.now(timezone.utc)
    at = now.isoformat()
    if (now - datetime.fromisoformat(status["at"])).total_seconds() > 180:
        raise RuntimeError(f"Training controller snapshot is stale: {status['at']}")
    jobs = status["jobs"]
    arms = {arm: record_arm(run, output, arm, expected, jobs[f"fit-{arm}"], at)
            for arm, expected in binding.items()}
    evaluations = {name: {field: job[field] for field in ("JobId", "phase", "complete")}
                   for name, job in jobs.items() if name.startswith("eval-")}
    write_json(output / "latest.json", {"at": at, "native_status_at": status["at"], "stage": status["stage"],
                                       "private_gpu_peak": status.get("private_gpu_peak"),
                                       "controller_failures": status.get("failures", []),
                                       "training_arms": arms, "evaluations": evaluations})
    return all(jobs[f"fit-{arm}"]["complete"] for arm in binding)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("binding", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    binding = read_json(args.binding)
    while True:
        finished = capture(args.run, binding, args.output)
        if finished or args.once:
            return
        time.sleep(60)


if __name__ == "__main__":
    main()
