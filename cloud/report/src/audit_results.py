"""Reconcile FinConserve results with the frozen cohort and compare paired CIKs."""
import argparse
from decimal import Decimal
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from src.eval_main import METRICS, N_SAMPLES, SLICES, cluster_metrics
from src.eval_ipac_bootstrap import company_cluster_bootstrap_ci
from src.finrate_tracking import predictions as parse_tracking_predictions, prose_predictions
from src.write_report import CORE_MODELS, EVAL_FILES, FINRATE

COMPARISONS = (
    ("M2 vs B3", "m2-7b", "greedy", "b3-7b", "greedy"),
    ("M2 7B vs B2a", "m2-7b", "greedy", "b2a", "greedy"),
    ("M2 vs M1", "m2-7b", "greedy", "m1-7b", "greedy"),
    ("M2 vs A1", "m2-7b", "greedy", "a1-7b", "greedy"),
    ("M2 vs A2", "m2-7b", "greedy", "a2-7b", "greedy"),
    ("B1 ledger vs CoT", "b1-32b-ledger", "greedy", "b1-32b-cot", "greedy"),
    ("B2b weighted vs B2a", "b2b", "greedy", "b2a", "greedy"),
    ("B2 single vs dual", "b2-single", "greedy", "b2a", "greedy"),
    ("M2 7B vs 3B", "m2-7b", "greedy", "m2-3b", "greedy"),
    ("M2 14B vs 7B", "m2-14b", "greedy", "m2-7b", "greedy"),
    ("M2 14B vs 32B ledger", "m2-14b", "greedy", "b1-32b-ledger", "greedy"),
    ("M2 7B IPAC vs majority at N=32", "m2-7b", "ipac_32", "m2-7b", "majority_32"),
    ("M2 7B IPAC N=32 vs N=1", "m2-7b", "ipac_32", "m2-7b", "ipac_1"),
    ("M2 7B IPAC at N=32 vs greedy", "m2-7b", "ipac_32", "m2-7b", "greedy"),
)
APPLE_PAIR = "320193_2024_2025"


def read_json(path):
    return json.loads(path.read_bytes())


def read_cohort(run, split="test"):
    path = run / f"phase1/verl_etr/ledger_pot_{split}.parquet"
    cohort = {}
    for batch in pq.ParquetFile(path).iter_batches(columns=["extra_info"]):
        for row in batch.to_pylist():
            row = row["extra_info"]
            pair = row["pair_id"]
            assert pair not in cohort, f"Duplicate frozen pair {pair}"
            cohort[pair] = (row["cik"], tuple(name for name in SLICES if row[f"slice_{name}"]))
    return cohort


def read_arm(run, arm, cohort, *, directory=None, greedy_only=False):
    directory = directory if directory is not None else run / "eval"
    summary = read_json(directory / f"{arm}.json")
    ipac = arm in EVAL_FILES and not greedy_only
    methods = {"greedy", *(f"{mode}_{n}" for mode in ("majority", "ipac") for n in N_SAMPLES)} if ipac else {"greedy"}
    assert set(summary) == methods, f"{arm} has unexpected methods"
    scores = {}
    with (directory / f"{arm}.predictions.jsonl").open() as trace:
        for line in trace:
            row = json.loads(line)
            pair = row["pair_id"]
            assert pair not in scores and pair in cohort, f"{arm} has invalid pair {pair}"
            assert (row["cik"], tuple(row["slices"])) == cohort[pair], f"{arm} changed cohort metadata for {pair}"
            assert len(row["rollouts"]) == (32 if ipac else 0), f"{arm} incomplete samples for {pair}"
            assert set(row["scores"]) == methods, f"{arm} incomplete scores for {pair}"
            for values in row["scores"].values():
                assert len(values) == len(METRICS) and all(math.isfinite(v) for v in values), (arm, pair)
                assert all(0 <= values[i] <= 1 for i in (0, 2, 3)) and values[1] >= 0, (arm, pair)
            scores[pair] = row["scores"]
    assert scores.keys() == cohort.keys(), f"{arm} coverage {len(scores)}/{len(cohort)}"
    for method in methods:
        assert set(summary[method]) == {"overall", *SLICES}, f"{arm} lacks slices"
        for name, outcome in summary[method].items():
            pairs = [pair for pair, (_, slices) in cohort.items() if name == "overall" or name in slices]
            assert outcome["pairs"] == len(pairs), (arm, method, name)
            assert outcome["companies"] == len({cohort[pair][0] for pair in pairs}), (arm, method, name)
            if not pairs:
                assert outcome["metrics"] is None, (arm, method, name)
                continue
            assert set(outcome["metrics"]) == set(METRICS), (arm, method, name)
            replay = cluster_metrics([{"cik": cohort[pair][0], "scores": scores[pair][method]}
                                      for pair in pairs], iterations=1000)
            for metric in METRICS:
                result = outcome["metrics"][metric]
                lo, hi = result["ci95"]
                assert math.isfinite(lo) and math.isfinite(hi) and lo <= hi, (arm, method, name, metric)
                expected = replay["metrics"][metric]
                if not np.allclose([result["mean"], lo, hi], [expected["mean"], *expected["ci95"]],
                                   rtol=1e-10, atol=1e-12):
                    raise ValueError(f"{arm} {method} {name} {metric} differs from the CIK-bootstrap replay")
    return scores


def read_transfer(run, prefix, key, arms=FINRATE):
    coverage = {}
    for arm in arms:
        path = run / f"eval/{prefix}-{arm}.json"
        summary = read_json(path)
        trace = read_json(path.with_suffix(".predictions.json"))
        ids = {row[key] for row in trace}
        assert len(trace) == len(ids) == summary["scored"] > 0, (prefix, arm)
        assert math.isclose(np.mean([row["hit"] for row in trace]), summary["accuracy"]), (prefix, arm)
        if prefix == "finrate":
            assert summary["bootstrap_cluster"] == "SEC CIK", (prefix, arm)
            clusters = [str(row["cluster"]) for row in trace]
            assert all(cik.isdigit() for cik in clusters) and len(set(clusters)) == summary["clusters"], (prefix, arm)
        else:
            assert summary["cluster"] == "table UID (published test has no CIK)", (prefix, arm)
            clusters = [row["table_id"] for row in trace]
        expected = company_cluster_bootstrap_ci(clusters, [row["hit"] for row in trace], n_boot=1000)
        if not np.allclose([summary["accuracy"], *summary["ci95"]], expected, rtol=1e-10, atol=1e-12):
            raise ValueError(f"{prefix} {arm} differs from the clustered bootstrap replay")
        coverage[arm] = ids
    if any(ids != coverage[arms[0]] for ids in coverage.values()):
        raise ValueError(f"{prefix} scored different question sets across arms")
    return len(coverage[arms[0]])


def read_finrate_tracking(run, arms=FINRATE, *, include_prose=False):
    cohort = read_json(run / "external/finrate-tracking-v1/cohort.json")
    items = cohort["items"]
    indexed = {item["question_id"]: item for item in items}
    if len(indexed) != len(items):
        raise ValueError("The frozen Fin-RATE cohort repeats a question")
    ciks = [item["cik"] for item in items]
    fields = ("recall", "all_target_facts", "target_precision")
    results = {}
    values = {}
    prose = {}

    def metric_vector(gold, predictions):
        matched = len(predictions & gold)
        return (matched / len(gold), float(matched == len(gold)),
                matched / len(predictions) if predictions else 0.0)

    def cluster_summary(samples, clusters=ciks):
        mean, low, high = company_cluster_bootstrap_ci(clusters, samples, n_boot=1000)
        return {"mean": mean, "ci95": [low, high]}

    def paired_deltas(measures, clusters=ciks):
        if "base-7b" not in measures:
            return {}
        return {arm: {field: cluster_summary(data[field] - measures["base-7b"][field], clusters) for field in fields}
                for arm, data in measures.items() if arm != "base-7b"}

    for arm in arms:
        path = run / f"eval/finrate-tracking-v1/{arm}.json"
        scores = read_json(path)
        traces = read_json(path.with_suffix(".predictions.json"))
        if ([row["question_id"] for row in traces] != list(indexed)
                or scores["scored"] != len(items) or scores["clusters"] != len(set(ciks))
                or scores["eligible"] != cohort["candidates"] or scores["excluded"] != cohort["excluded"]
                or scores["bootstrap_cluster"] != "SEC CIK"):
            raise ValueError(f"Mismatched Fin-RATE coverage for {arm}")
        recounted_prose = []
        for row in traces:
            reference = indexed[row["question_id"]]
            if any(row[field] != reference[field] for field in ("cik", "doc_ids", "gold")):
                raise ValueError(f"Fin-RATE trace changed the frozen reference for {row['question_id']}")
            gold = {(year, unit, op, Decimal(value)) for year, unit, op, value in row["gold"]}
            predictions = {(year, unit, op, Decimal(value)) for year, unit, op, value in row["predicted"]}
            if predictions != parse_tracking_predictions(row["output"]):
                raise ValueError(f"Fin-RATE parsed facts differ from the raw answer for {row['question_id']}")
            expected = metric_vector(gold, predictions)
            if tuple(row[field] for field in fields) != expected:
                raise ValueError(f"Fin-RATE numeric scores changed for {row['question_id']}")
            if include_prose:
                question = reference["messages"][1]["content"].rsplit("\n\nQuestion: ", 1)[1]
                recounted_prose.append(metric_vector(gold, prose_predictions(row["output"], question)))
        values[arm] = {field: np.asarray([row[field] for row in traces]) for field in fields}
        for field, observed in values[arm].items():
            recomputed = cluster_summary(observed)
            actual = scores["metrics"][field]
            if not np.allclose([recomputed["mean"], *recomputed["ci95"]],
                               [actual["mean"], *actual["ci95"]], rtol=1e-10, atol=1e-12):
                raise ValueError(f"Fin-RATE CIK-bootstrap differs for {arm} {field}")
        results[arm] = scores
        if include_prose:
            prose[arm] = dict(zip(fields, np.asarray(recounted_prose).T))

    result = {"questions": len(items), "companies": len(set(ciks)), "metrics": results,
              "paired_vs_base_7b": paired_deltas(values)}
    if include_prose:
        result["including_prose"] = {
            "metrics": {arm: {field: cluster_summary(samples) for field, samples in data.items()}
                        for arm, data in prose.items()},
            "paired_vs_base_7b": paired_deltas(prose),
        }
        train = read_cohort(run, "train")
        train_ciks = {int(cik) for cik, _ in train.values()}
        expected = read_json(run / "phase1/verl_etr/cohort.json")["splits"]["train"]
        if len(train) != expected["pairs"] or len(train_ciks) != expected["companies"]:
            raise ValueError("Wharton training CIK coverage differs from the frozen cohort")
        seen = np.asarray([int(cik) in train_ciks for cik in ciks], dtype=bool)
        strata = {}
        for name, selected in (("seen_wharton_train", seen), ("unseen_wharton_train", ~seen)):
            clusters = np.asarray(ciks)[selected].tolist()
            scoped = {arm: {field: samples[selected] for field, samples in data.items()}
                      for arm, data in prose.items()}
            strata[name] = {"questions": len(clusters), "companies": len(set(clusters)), "metrics": {},
                            "paired_vs_base_7b": {}}
            if clusters:
                strata[name]["metrics"] = {
                    arm: {field: cluster_summary(samples, clusters) for field, samples in data.items()}
                    for arm, data in scoped.items()
                }
                strata[name]["paired_vs_base_7b"] = paired_deltas(scoped, clusters)
        result["including_prose"]["by_wharton_train_cik"] = strata
    return result


def case_inputs(run, pairs=None):
    source = pq.ParquetFile(run / "phase1/verl_etr/ledger_pot_test.parquet")
    for batch in source.iter_batches(columns=["extra_info", "reward_model"]):
        for row in batch.to_pylist():
            info = row["extra_info"]
            if pairs is None or info["pair_id"] in pairs:
                yield info, json.loads(row["reward_model"]["ground_truth"])


def read_case_predictions(run, arm, pairs):
    found = {}
    with (run / f"eval/{arm}.predictions.jsonl").open() as trace:
        for line in trace:
            row = json.loads(line)
            if row["pair_id"] not in pairs:
                continue
            factors = row["greedy_factor_deltas"]
            total = math.fsum(factors.values())
            found[row["pair_id"]] = {
                "output": row["greedy_output"],
                "factor_deltas_pp": factors,
                "factor_sum_pp": total,
                "headline_error_pp": abs(row["headline_delta_pp"] - total),
                "evidence_rows": row["greedy_evidence_rows"],
                "scores": dict(zip(METRICS, row["scores"]["greedy"])),
            }
            if found.keys() == pairs:
                break
    assert found.keys() == pairs, f"Missing predictions for {arm} qualitative cases"
    return found


def audit_cases(run, arms, cohort):
    top2, acvr = METRICS.index("top2_em"), METRICS.index("acvr")
    candidates = set()
    for pair, (_, slices) in cohort.items():
        if "high_cancellation" not in slices:
            continue
        m2 = arms["m2-7b"][pair]["greedy"]
        b3 = arms["b3-7b"][pair]["greedy"]
        if b3[top2] == m2[top2] == 1 and b3[acvr] == 1 and m2[acvr] == 0:
            candidates.add(pair)
    best = max(
        ((info["kappa"], info["pair_id"]) for info, _ in case_inputs(run, candidates)),
        default=None,
    )
    assert APPLE_PAIR in cohort, "Apple FY24–FY25 missing from the frozen test cohort"
    chosen = {APPLE_PAIR}
    if best:
        chosen.add(best[1])
    traces = {arm: read_case_predictions(run, arm, chosen) for arm in ("m2-7b", "b3-7b")}
    return {
        "high_cancellation_contrast_count": len(candidates),
        "high_cancellation_contrast_pair": best[1] if best else None,
        "cases": {
            info["pair_id"]: {
                "cik": info["cik"],
                "kappa": info["kappa"],
                "headline_delta_pp": gt["headline_delta_pp"],
                "reference_factors_pp": gt["gt_factor_deltas"],
                "reference_evidence_rows": gt["gt_evidence_rows"],
                "disclosed_rows": {"prev": gt["prev_rows"], "curr": gt["curr_rows"]},
                "predictions": {arm: records[info["pair_id"]] for arm, records in traces.items()},
            }
            for info, gt in case_inputs(run, chosen)
        },
    }


def paired_delta(pairs, cohort, left, right, left_method, right_method):
    values = np.asarray([left[p][left_method] for p in pairs]) - np.asarray([right[p][right_method] for p in pairs])
    companies, codes = np.unique([cohort[p][0] for p in pairs], return_inverse=True)
    sums = np.zeros((len(companies), len(METRICS)), dtype=np.float64)
    np.add.at(sums, codes, values)
    counts = np.bincount(codes)
    samples = np.random.default_rng(42).integers(0, len(companies), size=(1000, len(companies)))
    intervals = np.percentile(sums[samples].sum(axis=1) / counts[samples].sum(axis=1)[:, None], [2.5, 97.5], axis=0)
    return {
        "pairs": len(pairs), "companies": len(companies),
        "metrics": {metric: {"mean": float(values[:, i].mean()), "ci95": [float(v) for v in intervals[:, i]]}
                    for i, metric in enumerate(METRICS)},
    }


def audit(run):
    cohort = read_cohort(run)
    coverage = read_json(run / "phase1/verl_etr/cohort.json")["splits"]["test"]
    assert len(cohort) == coverage["pairs"] and len({cik for cik, _ in cohort.values()}) == coverage["companies"]
    expected = [path for arm in CORE_MODELS for path in (f"{arm}.json", f"{arm}.predictions.jsonl")]
    expected += [path for arm in FINRATE for prefix in ("tatqa",)
                 for path in (f"{prefix}-{arm}.json", f"{prefix}-{arm}.predictions.json")]
    missing = [path for path in expected if not (run / "eval" / path).is_file()]
    result = {"test_cohort": coverage, "expected_eval_files": len(expected), "missing_eval_files": missing}
    if missing:
        return result
    arms = {arm: read_arm(run, arm, cohort) for arm in CORE_MODELS}
    result["transfer_coverage"] = {"tatqa": read_transfer(run, "tatqa", "qid")}
    result["bootstrap_replay"] = {
        "iterations": 1000, "wharton_cluster": "CIK", "wharton_replayed_model_arms": list(arms),
        "finrate_cluster": "SEC CIK", "tatqa_cluster": "table UID", "transfer_replayed_arms": list(FINRATE),
    }
    tracking = [f"finrate-tracking-v1/{arm}{ending}" for arm in FINRATE for ending in (".json", ".predictions.json")]
    result["missing_finrate_tracking_files"] = [path for path in tracking if not (run / "eval" / path).is_file()]
    if not result["missing_finrate_tracking_files"]:
        result["finrate_tracking"] = read_finrate_tracking(run, include_prose=True)
    result["qualitative_audit"] = audit_cases(run, arms, cohort)
    result["paired_deltas"] = {
        label: {
            scope: paired_delta(pairs, cohort, arms[left], arms[right], lm, rm)
            for scope, pairs in (
                ("overall", list(cohort)),
                *((tag, [p for p, (_, slices) in cohort.items() if tag in slices]) for tag in SLICES),
            ) if pairs
        }
        for label, left, lm, right, rm in COMPARISONS
    }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit(args.run)
    output = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        with args.output.open("x") as stream:
            stream.write(output)
    else:
        print(output, end="")
