"""Publish the verified files of one completed evaluation attempt."""
import argparse
import hashlib
import json
import os
from pathlib import Path


def expected_artifacts(arm, transfer):
    if arm == "baselines-2048":
        return [file for name in ("b1-32b-cot", "b1-32b-ledger", "base-7b", "b2-single", "b2a", "b2b")
                for file in expected_artifacts(name, False)]
    files = [f"{arm}.json", f"{arm}.predictions.jsonl"]
    if arm in {"b3-7b", "m1-7b", "a1-7b", "a2-7b", "m2-3b", "m2-7b", "m2-14b"}:
        files.append(f"{arm}.checkpoint-selection.json")
    if transfer:
        for prefix in (f"tatqa-{arm}", f"finrate-tracking-v1/{arm}"):
            files.extend([f"{prefix}.json", f"{prefix}.predictions.json"])
    return files


def fingerprint(path):
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        if not size:
            raise ValueError(f"Empty evaluation output at {path}")
        return {"bytes": size, "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}


def publish(stage, canonical, names, *, reuse):
    ready = stage / "ready-to-publish.json"
    if not reuse and not ready.exists():
        result = {name: fingerprint(stage / name) for name in names}
        temporary = ready.with_suffix(".partial")
        with temporary.open("x") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.rename(ready)
    expected = json.loads(ready.read_text())
    if expected != {name: fingerprint(stage / name) for name in names}:
        raise ValueError(f"Evaluation output changed after completion at {stage}")
    for name in names:
        dest = canonical / name
        if dest.exists() and fingerprint(dest) != expected[name]:
            raise ValueError(f"Existing evaluation result differs from {stage / name}")
    for name in names:
        dest = canonical / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(stage / name, dest)
        except FileExistsError:
            if fingerprint(dest) != expected[name]:
                raise ValueError(f"Concurrent output changed at {dest}") from None
    print(f"Published {len(expected)} verified evaluation files from {stage}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("canonical", type=Path)
    parser.add_argument("arm", choices=("baselines-2048", "b3-7b", "m1-7b", "m2-3b", "m2-7b", "m2-14b", "a1-7b", "a2-7b"))
    parser.add_argument("attempt", choices=("a1", "a2"))
    parser.add_argument("--transfer", action="store_true")
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    stages = args.canonical / "attempts" / args.arm
    stage = stages / args.attempt
    if args.reuse:
        stage = next((p.parent for p in sorted(stages.glob("a*/ready-to-publish.json"))), None)
        if stage is None:
            raise SystemExit(3)
    publish(stage, args.canonical, expected_artifacts(args.arm, args.transfer), reuse=args.reuse)


if __name__ == "__main__":
    main()
