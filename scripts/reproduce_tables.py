"""Recompute and verify the study's result tables using only the released scores."""

import csv
import math
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {
    "wharton.csv": 1710,
    "paired.csv": 60,
    "main.csv": 16,
    "diagnostic_slices.csv": 64,
    "step250.csv": 30,
    "ipac_vs_vote.csv": 1600,
    "transfer.csv": 177,
}


def compare(name, expected_rows):
    def rows(path):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.reader(stream))

    reference = rows(ROOT / "results" / name)
    generated = rows(ROOT / "artifacts/replayed" / name)
    if len(reference) != expected_rows + 1 or generated[0] != reference[0]:
        raise ValueError(f"{name} header or reference length differs")
    for i, (a, b) in enumerate(zip(reference, generated, strict=True), 1):
        for key, left, right in zip(reference[0], a, b, strict=True):
            if left != right and not math.isclose(
                float(left), float(right), rel_tol=1e-10, abs_tol=1e-12
            ):
                raise ValueError((name, i, key, left, right))
    print(f"Verified {name} ({expected_rows} rows)")


def main():
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for args in (
        ["-m", "scripts.split_ids"],
        ["scripts/study.py", "check"],
        ["scripts/bootstrap.py"],
        ["-m", "scripts.transfer"],
        ["scripts/tables.py"],
        ["scripts/curve.py"],
    ):
        subprocess.run([sys.executable, "-B", *args], env=env, cwd=ROOT, check=True)
    for name, count in EXPECTED.items():
        compare(name, count)


if __name__ == "__main__":
    main()
