"""Fetch pinned public inputs or record existing model snapshots under an experiment root."""

import argparse
import subprocess
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

from study import RECORDS, ROOT, digest, read, write

FINRATE = "284b1b4f6cd1e58574f1f1d17c29b35c6aa72cce"
TATQA = "870accc41953dcde885aabeb963d94aabdc0fbc3"
SEC_DIGEST = "e7c4b10f0d1e52e297fa568f45895ae795136bc5424d109a7bd2a5ac775dae9b"


def fetch(url, path, expected):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        with NamedTemporaryFile(dir=path.parent) as f:
            subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", f.name, url], check=True)
            if digest(Path(f.name)) != expected:
                raise ValueError(f"Download differs from the frozen revision of {path.name}")
            path.hardlink_to(f.name)
    if digest(path) != expected:
        raise ValueError(f"Input checksum mismatch: {path}")


def wharton(run):
    source = run.parents[1] / "data/pwbm/etr_published.parquet"
    reference = read(RECORDS / "cohort.json")
    fetch(
        "https://pwbm-website-data.s3.us-east-1.amazonaws.com/etr/production/etr_published.parquet",
        source,
        reference["source_sha256"],
    )
    output = run / "phase1/verl_etr"
    if not (output / "cohort.json").exists():
        subprocess.run(
            [
                sys.executable,
                "-m",
                "src.inspect_and_build_data",
                "--input-parquet",
                source,
                "--out-dir",
                output,
            ],
            cwd=ROOT,
            check=True,
        )
    if read(output / "cohort.json") != reference:
        raise ValueError("Unexpected company split")
    subprocess.run(["sha256sum", "--check", RECORDS / "processed.SHA256SUMS"], cwd=output, check=True)


def models(run, sizes):
    from huggingface_hub import snapshot_download

    for size in sizes:
        info = read(RECORDS / "models.json")[size]
        folder = snapshot_download(
            info["repo"],
            revision=info["revision"],
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"],
        )
        write(run / f"preflight/qwen-{size}b.json", {**info, "path": str(Path(folder).resolve())})


def external(run, tickers):
    from huggingface_hub import hf_hub_download

    if not tickers:
        raise ValueError("Supply the SEC company_tickers.json with --tickers")
    tickers_digest = digest(tickers)
    if tickers_digest != SEC_DIGEST:
        print("Different SEC snapshot. Will require byte-identical derived Fin-RATE inputs.")
    base = run.parents[1] / "data/external"
    name = "tatqa_dataset_test_gold.json"
    fetch(
        f"https://raw.githubusercontent.com/NExTplusplus/TAT-QA/{TATQA}/dataset_raw/{name}",
        base / "TAT-QA" / TATQA / name,
        "c4d08418359c1d76468dec420ee748a37f48c06b63cb8ec2766f19d5d314b597",
    )
    folder = base / "Fin-RATE" / FINRATE
    for asset in ["qa/LT-QA.json", "corpus/corpus.zip"]:
        hf_hub_download(
            "GGLabYale/Fin-RATE", asset, repo_type="dataset", revision=FINRATE, local_dir=folder
        )
    tokenizer = read(run / "preflight/qwen-7b.json")["path"]
    cohort = run / "external/finrate-tracking-v1/cohort.json"
    cohort.parent.mkdir(parents=True, exist_ok=True)
    expected = "042474f70acd352e6f299866199b5a560aa444cf8919341ad3970bcdbab8056e"
    if not cohort.exists():
        from tempfile import TemporaryDirectory

        with TemporaryDirectory(dir=cohort.parent) as work:
            dataset = Path(work)
            for name in ("qa", "corpus"):
                (dataset / name).symlink_to(folder / name, target_is_directory=True)
            (dataset / "company_tickers.json").symlink_to(tickers.resolve())
            candidate = dataset / "cohort.json"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "cloud.prepare.finrate_tracking",
                    "prepare",
                    "--dataset",
                    dataset,
                    "--tokenizer",
                    tokenizer,
                    "--output",
                    candidate,
                ],
                cwd=ROOT,
                check=True,
            )
            if digest(candidate) != expected:
                raise ValueError(f"Cohort mismatch. Use SEC snapshot with SHA-256 {SEC_DIGEST}")
            cohort.hardlink_to(candidate)
            write(
                cohort.parent / "inputs.json", {"SEC_sha256": tickers_digest, "cohort_sha256": expected}
            )
    if digest(cohort) != expected:
        raise ValueError("Fin-RATE cohort differs from the paper")
    proof = cohort.parent / "gpu-a1/cohort.SHA256SUMS"
    proof.parent.mkdir(exist_ok=True)
    proof.write_text(f"{expected}  {cohort}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("action", choices=["wharton", "models", "external"])
    parser.add_argument("--sizes", choices=["3", "7", "14", "32"], nargs="+", default=["7"])
    parser.add_argument("--tickers", type=Path)
    args = parser.parse_args()
    run = args.run.resolve(strict=True)
    if args.action == "wharton":
        wharton(run)
    elif args.action == "models":
        models(run, args.sizes)
    else:
        external(run, args.tickers)
