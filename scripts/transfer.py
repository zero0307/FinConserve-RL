"""Recreate TAT-QA and Fin-RATE uncertainty from anonymous cluster totals."""

import argparse
import csv
import json
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
METRICS = ("recall", "all_target_facts", "target_precision")


def read(path):
    return json.loads(path.read_bytes())


def export(run, target):
    import pyarrow.parquet as pq

    from cloud.report.src.finrate_tracking import prose_predictions

    final = run / "final-eval-full350-a2"
    evaluation = final / "eval"
    arms = read(final / "figure_data.json")["tatqa"]
    train = pq.read_table(run / "phase1/verl_etr/ledger_pot_train.parquet", columns=["extra_info"])
    seen = {int(info["cik"]) for info in train["extra_info"].to_pylist()}
    cohort = read(run / "external/finrate-tracking-v1/cohort.json")["items"]
    totals = defaultdict(lambda: defaultdict(list))
    for arm in arms:
        for row in read(evaluation / f"tatqa-{arm}.predictions.json"):
            totals["arithmetic", arm, "accuracy"][str(row["table_id"])].append(row["hit"])
        traces = read(evaluation / "finrate-tracking-v1" / f"{arm}.predictions.json")
        for row, ref in zip(traces, cohort, strict=True):
            if row["question_id"] != ref["question_id"] or row["cik"] != ref["cik"]:
                raise ValueError("Fin-RATE reference order changed")
            company = str(row["cik"])
            question = ref["messages"][1]["content"].rsplit("\n\nQuestion: ", 1)[1]
            predicted = prose_predictions(row["output"], question)
            gold = {(year, unit, op, Decimal(value)) for year, unit, op, value in ref["gold"]}
            hits = len(predicted & gold)
            values = (
                hits / len(gold),
                float(hits == len(gold)),
                hits / len(predicted) if predicted else 0,
            )
            for metric, value in zip(METRICS, values):
                totals["strict", arm, metric][company].append(row[metric])
                totals["including_prose", arm, metric][company].append(value)

    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["protocol", "arm", "metric", "cluster_index", "stratum", "count", "total"])
        for (protocol, arm, metric), groups in sorted(totals.items()):
            for index, group in enumerate(sorted(groups)):
                stratum = ""
                if protocol != "arithmetic":
                    stratum = "seen_wharton_train" if int(group) in seen else "unseen_wharton_train"
                values = groups[group]
                writer.writerow([protocol, arm, metric, index, stratum, len(values), sum(values)])


def check(path):
    totals = defaultdict(dict)
    with path.open() as stream:
        for r in csv.DictReader(stream):
            key = r["protocol"], r["arm"], r["metric"]
            index = int(r["cluster_index"])
            assert index not in totals[key]
            totals[key][index] = (r["stratum"], int(r["count"]), float(r["total"]))
    with (RESULTS / "transfer.csv").open(encoding="utf-8-sig") as stream:
        records = list(csv.DictReader(stream))
    if len(records) != 177:
        raise ValueError("Unexpected transfer table size")
    for r in records:
        groups = totals[r["protocol"], r["arm"], r["metric"]]
        control = totals[r["protocol"], r["subtract"], r["metric"]] if r["subtract"] else None
        counts, scores = [], []
        for index, (stratum, count, score) in sorted(groups.items()):
            if r["subset"] not in ("overall", stratum):
                continue
            if control is not None:
                assert control[index][:2] == (stratum, count)
                score -= control[index][2]
            counts.append(count)
            scores.append(score)
        assert len(scores) == int(r["clusters"]) and sum(counts) == int(r["questions"])
        samples = np.random.default_rng(42).integers(0, len(scores), size=(1000, len(scores)))
        boot = np.array(scores)[samples].sum(axis=1) / np.array(counts)[samples].sum(axis=1)
        calculated = np.r_[sum(scores) / sum(counts), np.percentile(boot, [2.5, 97.5])] * 100
        np.testing.assert_allclose(
            calculated,
            [float(r[k]) for k in ("point", "lo95", "hi95")],
            atol=1e-10,
            rtol=1e-10,
            err_msg=str(r),
        )
    print(f"Verified {len(records)} transfer estimates and intervals.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-run", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.from_run:
        if not args.output:
            parser.error("--from-run requires a new --output CSV path")
        export(args.from_run, args.output)
    else:
        check(args.output or RESULTS / "transfer_clusters.csv")
