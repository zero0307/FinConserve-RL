"""List the frozen evaluation jobs or run a single one on provisioned H200 workers."""

import argparse
import subprocess
import sys
from pathlib import Path

from study import OPS, RECORDS, read


def main():
    jobs = read(RECORDS / "eval_gpus.json")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("action", choices=("list", "select", "wharton", "step250", "transfer"))
    parser.add_argument("arm", nargs="?")
    parser.add_argument("--attempt", default="a1")
    args = parser.parse_args()
    if args.action == "list":
        print("action arm H200")
        for job, gpus in jobs.items():
            print(*job.split("/"), gpus)
        return
    key = f"{args.action}/{args.arm}"
    if key not in jobs:
        parser.error("Unknown job. Use list for the action, arm and GPU count.")
    run = args.run.resolve(strict=True)
    script = run / OPS / "scripts/full350_eval_task.py"
    subprocess.run(
        [sys.executable, "-B", script, run, args.action, args.arm, args.attempt, str(jobs[key])],
        check=True,
    )


if __name__ == "__main__":
    main()
