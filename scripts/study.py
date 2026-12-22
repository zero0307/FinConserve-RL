"""Prepare the original stage-specific import paths and freeze validation before testing."""

import argparse
import json
import shutil
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / "records"
OPS = "pipeline-operations-eval-seven-report-1207"
WHARTON = "pipeline-source-full350-eval-cap32"
FINRATE = "pipeline-source-full350-a2-finrate"
REPORT = "pipeline-source-full-bestval-step250-report"
FINAL = "final-eval-full350-a2"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    payload = json.dumps(data, indent=2, sort_keys=True) + "\n"
    if path.exists() and path.read_text() == payload:
        return
    with path.open("x") as stream:
        stream.write(payload)


def check_sources():
    for row in read(RECORDS / "source_manifest.json"):
        if digest(ROOT / row["file"]) != row["public_sha256"]:
            raise ValueError(f"Release source changed: {row['file']}")
    for arm, item in read(RECORDS / "validation.json").items():
        winner = min(item["scores"], key=lambda x: (-x["top2_hits"], x["acvr_violations"], x["step"]))
        if winner["step"] != item["step"]:
            raise ValueError(f"Unexpected validation selection for {arm}")
    print("Verified release sources and paper checkpoint ranking.")


def init(run):
    check_sources()
    if run.exists():
        raise FileExistsError(f"Choose a fresh run directory: {run}")
    run.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=run.parent) as tmp:
        staging = Path(tmp) / "study"
        staging.mkdir()
        for name in ["phase1", "preflight", "external", "eval"]:
            (staging / name).mkdir()
        final = staging / FINAL
        final.mkdir()
        for name in ["phase1", "preflight", "external"]:
            (final / name).symlink_to(Path("..") / name, target_is_directory=True)
        # Keep the generation and report parsers separate, as in the original run.
        common = ["__init__", "ledger_reward", "prompts", "eval_ipac_bootstrap"]
        for name, modules in [
            (WHARTON, ["eval_main", "eval_external_tatqa", "parallel_ipac"]),
            (FINRATE, ["finrate_tracking"]),
            (REPORT, []),
        ]:
            dest = staging / name / "src"
            dest.mkdir(parents=True)
            for module in common + modules:
                shutil.copyfile(ROOT / "src" / f"{module}.py", dest / f"{module}.py")
        for source in (ROOT / "cloud/report/src").glob("*.py"):
            shutil.copyfile(source, staging / REPORT / "src" / source.name)
        scripts = staging / OPS / "scripts"
        scripts.mkdir(parents=True)
        for source in (ROOT / "cloud/operations/scripts").iterdir():
            if source.suffix in {".py", ".json"}:
                shutil.copyfile(source, scripts / source.name)
        subprocess.run(
            ["patch", "--batch", "-p1", "-i", str(ROOT / "cloud/portable-validation.patch")],
            cwd=scripts.parent,
            check=True,
        )
        candidates = {
            k: [row["step"] for row in v["scores"]] for k, v in read(RECORDS / "validation.json").items()
        }
        write(scripts / "candidate_steps.json", candidates)
        for name in (OPS, WHARTON, FINRATE, REPORT):
            directory = staging / name
            files = sorted(p for p in directory.rglob("*") if p.is_file())
            lines = [f"{digest(p)}  {p.relative_to(directory)}\n" for p in files]
            (staging / f"{name}.SHA256SUMS").write_text("".join(lines))
            subprocess.run(
                ["sha256sum", "--check", "--quiet", f"../{name}.SHA256SUMS"], cwd=directory, check=True
            )
        staging.rename(run)
    print("Initialized", run)


def freeze(run):
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    sys.path.insert(0, str(run / OPS / "scripts"))
    import cloud_best_validation as validation
    from full350_eval_task import ARMS, verified_gate

    selected = {}
    for arm in ARMS:
        validation.selected_model(run, arm)
        file = validation.output_dir(run, arm) / "selected.json"
        selected[arm] = digest(file)
    model = read(run / "preflight/qwen-7b.json")["path"]
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    cohort = run / "phase1/verl_etr/ledger_pot_val.parquet"
    rows = pq.read_table(cohort, columns=["prompt", "extra_info"]).to_pylist()
    excluded = []
    for row in rows:
        ids = tokenizer.apply_chat_template(
            row["prompt"], add_generation_prompt=True, tokenize=True, return_dict=False
        )
        if len(ids) > 1536:
            excluded.append({"pair_id": row["extra_info"]["pair_id"], "prompt_tokens": len(ids)})
    if len(rows) != 2371 or len(excluded) != 1:
        raise ValueError("Validation cohort differs from the paper")
    proof = run / "control/full350-a2/validation-cohort-exclusion.json"
    write(
        proof,
        {
            "frozen_rows": len(rows),
            "online_replay_rows": len(rows) - len(excluded),
            "prompt_limit": 1536,
            "excluded": excluded,
            "cohort_sha256": digest(cohort),
        },
    )
    write(
        run / FINAL / "bestval-lock.json",
        {
            "arms": selected,
            "training_step": 350,
            "validation_exclusion_sha256": digest(proof),
            "validation_max_tokens": 2048,
            "validation_rows": len(rows),
        },
    )
    verified_gate(run)
    print("Locked all seven validation selections.")


def report(run):
    # The original audit used an earlier B2a run as a TAT-QA cohort anchor.
    # Check the current B2a identity against its frozen digest before reusing the trace.
    trace = run / FINAL / "eval/tatqa-b2a.predictions.json"
    ids = sorted((row["qid"], row["table_id"], row["gold"], row["scale"]) for row in read(trace))
    anchor = sha256(json.dumps(ids, sort_keys=True).encode()).hexdigest()
    if anchor != "38cff8a3c07ec1181c73f185611bde92464e7dbc84a11faf8c9165bb435ec63c":
        raise ValueError("TAT-QA cohort mismatch")
    baseline = run / "eval" / trace.name
    if not baseline.exists():
        baseline.symlink_to(trace)
    subprocess.run(
        [sys.executable, "-B", str(run / OPS / "scripts/full350_report.py"), str(run)], check=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "init", "freeze", "report"])
    parser.add_argument("run", type=Path, nargs="?")
    args = parser.parse_args()
    if args.action == "check":
        check_sources()
    elif args.run is None:
        parser.error("Please supply a run directory.")
    else:
        {"init": init, "freeze": freeze, "report": report}[args.action](args.run.resolve())
