"""Validate the four reported metrics and add the median of pair-level MAEs.
Run from the repository root with Python, PyArrow and NumPy.
"""

import csv
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

root = Path(__file__).resolve().parents[1] / "results"
if not __debug__:
    raise RuntimeError("Verification requires assertions. Run Python without -O.")
figure = root / "figure_data.json"
published = json.loads(figure.read_bytes())
metrics = ["top2_em", "mae_pp", "acvr", "evidence_f1"]
scopes = ["overall", "unseen_lexicon", "custom_tag", "high_cancellation", "structure_shift"]
scales = [100, 1, 100, 100, 1]
units = ["top2_em_pct", "mae_pp", "acvr_pct", "evidence_f1_pct", "median_ae_pp"]
parquet = pq.ParquetFile(root / "wharton_pair_scores.parquet")
arrays = {}
first = parquet.read_row_group(0)
for g in range(parquet.num_row_groups):
    table = parquet.read_row_group(g)
    assert all(table[c].equals(first[c]) for c in ["pair_index", "company_group", *scopes[1:]])
    key = tuple(table[c][0].as_py() for c in ("stage", "arm", "method"))
    assert key not in arrays
    arrays[key] = np.column_stack([table[m].to_numpy() for m in metrics])
assert len(arrays) == 342
ciks = np.array(first["company_group"].to_pylist())
assert len(set(first["pair_index"].to_pylist())) == len(ciks) == 5492
stats = []
paired = []


def verify_scope(scope):
    mask = np.ones(len(ciks), bool) if scope == "overall" else first[scope].to_numpy()
    ids, group = np.unique(ciks[mask], return_inverse=True)
    draws = np.random.default_rng(42).integers(0, len(ids), size=(1000, len(ids)))
    multiplicity = np.array([np.bincount(row, minlength=len(ids)) for row in draws], dtype=np.int32)
    totals = multiplicity @ np.bincount(group)

    def median_boot(error):
        # Each pair is repeated once for every draw of its company. For even n, average both middle ranks.
        positive = error > 0
        zero_counts = multiplicity @ np.bincount(group[~positive], minlength=len(ids))
        selected = np.nonzero(zero_counts <= totals // 2)[0]
        answer = np.zeros(len(draws))
        if len(selected):
            order = np.argsort(error)
            ordered = error[order]
            freq = multiplicity[selected][:, group[order]]
            cumul = np.cumsum(freq, axis=1, dtype=np.int32)
            lower = (cumul <= ((totals[selected] - 1) // 2)[:, None]).sum(axis=1)
            upper = (cumul <= (totals[selected] // 2)[:, None]).sum(axis=1)
            answer[selected] = (ordered[lower] + ordered[upper]) / 2
        return answer

    def record(out, prefix, means, boot, reference):
        assert reference["pairs"] == mask.sum() and reference["companies"] == len(ids)
        ci = np.percentile(boot, [2.5, 97.5], axis=0)
        row = {**prefix, "scope": scope, "pairs": int(mask.sum()), "companies": len(ids)}
        for j, (field, factor) in enumerate(zip(units, scales)):
            triple = [means[j], ci[0, j], ci[1, j]]
            if j < 4:
                ref = reference["metrics"][metrics[j]]
                stored = [ref["mean"], *ref["ci95"]]
                np.testing.assert_allclose(
                    triple, stored, atol=1e-12, rtol=1e-10, err_msg=str((prefix, scope, field))
                )
            for suffix, value in zip(["", "_lo95", "_hi95"], triple):
                row[field + suffix] = float(value) * factor
        out.append(row)

    cached = {}
    for (stage, arm, method), data in arrays.items():
        values = data[mask]
        by_cik = np.zeros((len(ids), 4))
        np.add.at(by_cik, group, values)
        boot_means = (multiplicity @ by_cik) / totals[:, None]
        median_reps = median_boot(values[:, 1])
        if method in ("greedy", "deterministic", "ipac_32"):
            for b in (0, 41, 999):
                check = np.median(np.repeat(values[:, 1], multiplicity[b, group]))
                assert median_reps[b] == check
        means = np.r_[values.mean(axis=0), np.median(values[:, 1])]
        boots = np.column_stack([boot_means, median_reps])
        if stage == "step250":
            ref = published["step250"][arm][method][scope]
            step = 250
        elif method == "deterministic":
            ref = published["b0"][arm][scope]
            step = ""
        else:
            ref = published["wharton"][arm][method][scope]
            step = published["selection"].get(arm, {}).get("step", "")
        if stage == "main":
            cached[arm, method] = (means, boots)
        decode, _, n = method.partition("_")
        record(
            stats,
            {"stage": stage, "arm": arm, "rl_step": step, "method": decode, "N": int(n) if n else ""},
            means,
            boots,
            ref,
        )
        if scope == "overall" and method in ("greedy", "deterministic"):
            print(stage, arm, means[4], np.percentile(median_reps, [2.5, 97.5]), flush=True)
    for title, rows in published["paired"].items():
        left, right = title.split(" − ")
        arm = left.split()[0].lower()
        other = right.split()[0].lower()
        method = "ipac_" + left.split("=")[-1] if "IPAC" in left else "greedy"
        a, ab = cached[arm, method]
        b, bb = cached[other, "greedy"]
        record(paired, {"comparison": title}, a - b, ab - bb, rows[scope])
    print("verified", scope, len(stats), len(paired), flush=True)


def compare(name, rows):
    with (root / name).open(encoding="utf-8-sig") as stream:
        expected = list(csv.DictReader(stream))
    for actual, reference in zip(rows, expected, strict=True):
        assert actual.keys() == reference.keys()
        for field, value in actual.items():
            if isinstance(value, float):
                if not np.isclose(value, float(reference[field]), rtol=1e-10, atol=1e-12):
                    raise ValueError((name, field, value, reference[field]))
            else:
                assert str(value) == reference[field], (field, value, reference[field])
    target = root.parent / "artifacts" / "replayed"
    target.mkdir(parents=True, exist_ok=True)
    with (target / name).open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


for scope in scopes:
    verify_scope(scope)

assert len(stats) == 1710 and len(paired) == 60
compare("wharton.csv", stats)
compare("paired.csv", paired)
print("Verified 8,850 point estimates and intervals for Wharton.")
