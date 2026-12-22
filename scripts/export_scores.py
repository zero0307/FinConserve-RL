"""Recover the frozen per-pair scores without running model inference."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("run", type=Path, help="Local run containing the frozen cohorts and evaluation logs")
parser.add_argument("out", type=Path)
args = parser.parse_args()
ROOT = args.out
ROOT.mkdir(parents=True, exist_ok=True)
run = args.run.resolve()
final = run / "final-eval-full350-a2"
source = run / "phase1/verl_etr/ledger_pot_test.parquet"
figures = json.loads((final / "figure_data.json").read_bytes())
slices = ["unseen_lexicon", "custom_tag", "high_cancellation", "structure_shift"]
records = pq.read_table(source, columns=["extra_info", "reward_model"]).to_pylist()
pairs = [r["extra_info"]["pair_id"] for r in records]
companies = [r["extra_info"]["cik"] for r in records]
pos = {pair: i for i, pair in enumerate(pairs)}
assert len(pos) == len(records) == 5492 and len(set(companies)) == 662
tags = [[s for s in slices if row["extra_info"]["slice_" + s]] for row in records]
targets = [json.loads(row["reward_model"]["ground_truth"])["gt_factor_deltas"] for row in records]
assert all(len(gt) == 10 for gt in targets)
raw = {}
sources = {}


def read_file(file):
    h = hashlib.sha256()
    with file.open("rb") as f:
        for line in f:
            h.update(line)
            item = json.loads(line)
            idx = pos[item["pair_id"]]
            assert item["cik"] == companies[idx] and set(item["slices"]) == set(tags[idx])
            yield idx, item
    sources[str(file.relative_to(run))] = h.hexdigest()


def check_error(idx, pred, recorded):
    gt = targets[idx]
    assert pred.keys() == gt.keys()
    error = sum(abs(pred[k] - v) for k, v in gt.items()) / len(gt)
    assert np.isclose(error, recorded, rtol=1e-12, atol=1e-12), (pairs[idx], error, recorded)


for arm in figures["b0"]:
    raw[("main", arm, "deterministic")] = np.full((len(pos), 4), np.nan)
for i, r in read_file(run / "phase1/b0-replay-a2/predictions.jsonl"):
    a = raw["main", r["arm"], "deterministic"]
    assert np.isnan(a[i, 0])
    check_error(i, r["factor_deltas"], r["scores"][1])
    a[i] = r["scores"]

for stage, folder, key in [("main", "eval", "wharton"), ("step250", "step250", "step250")]:
    for arm, methods in figures[key].items():
        print(stage, arm, len(methods), flush=True)
        data = np.full((len(pos), len(methods), 4), np.nan)
        for i, r in read_file(final / folder / (arm + ".predictions.jsonl")):
            assert np.isnan(data[i, 0, 0])
            assert set(r["scores"]) == set(methods)
            assert len(r["rollouts"]) == (32 if len(methods) > 1 else 0)
            assert targets[i] == r["gt_factor_deltas"]
            check_error(i, r["greedy_factor_deltas"], r["scores"]["greedy"][1])
            data[i] = [r["scores"][m] for m in methods]
        for j, method in enumerate(methods):
            raw[stage, arm, method] = data[:, j]
assert len(raw) == 342
path = ROOT / "wharton_pair_scores.parquet"
writer = None
# Dense, ordered company groups preserve the exact bootstrap draw order.
group_ids = np.unique(companies, return_inverse=True)[1].astype(np.int32)
base = {
    "pair_index": np.arange(len(pairs), dtype=np.int32),
    "company_group": group_ids,
    **{s: [s in t for t in tags] for s in slices},
}
for (stage, arm, method), values in raw.items():
    assert np.isfinite(values).all()
    assert np.isin(values[:, 0], [0, 1]).all() and (values[:, 1] >= 0).all()
    table = pa.table(
        {
            "stage": [stage] * len(pos),
            "arm": [arm] * len(pos),
            "method": [method] * len(pos),
            **base,
            "top2_em": values[:, 0],
            "mae_pp": values[:, 1],
            "acvr": values[:, 2],
            "evidence_f1": values[:, 3],
        }
    )
    if writer is None:
        writer = pq.ParquetWriter(path, table.schema, compression="zstd")
    writer.write_table(table)
writer.close()
for file in (source, final / "figure_data.json", final / "FINAL_RESULTS_REPORT.md"):
    sources[str(file.relative_to(run))] = hashlib.sha256(file.read_bytes()).hexdigest()
(ROOT / "source_sha256.json").write_text(json.dumps(sources, indent=2) + "\n")
print("rows", pq.ParquetFile(path).metadata.num_rows, "bytes", path.stat().st_size)
