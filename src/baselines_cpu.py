"""
CPU Baselines (B0a Exact Normalized Dictionary + B0b Character n-gram TF-IDF + Ridge/Linear Classifier).
Evaluates on unseen companies (test split) + all 4 diagnostic slices with float64 programmatic aggregation.
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

from src.inspect_and_build_data import normalize_label
from src.eval_main import SLICES, cluster_metrics, ledger_inputs, score
from src.ledger_reward import execute_ledger_kernel


def load_split_records(parquet_path: Path) -> List[Dict]:
    df = pd.read_parquet(parquet_path)
    records = []
    for _, row in df.iterrows():
        gt = json.loads(row["reward_model"]["ground_truth"])
        gt["extra_info"] = row["extra_info"]
        records.append(gt)
    return records


def evaluate_predictions(records: List[Dict], row_predictor, trace=None) -> Dict[str, float]:
    metrics = []
    for rec in records:
        ledger = {}
        for period in ("prev", "curr"):
            ledger[period] = [
                {"row_id": row["row_id"], "category": row_predictor(row["label"])}
                for row in rec[f"gt_{period}_full"]
            ]
        result = execute_ledger_kernel("<ledger>" + json.dumps(ledger) + "</ledger>", *ledger_inputs(rec))
        row_metrics = {
            "cik": rec["cik"], "scores": score(result, rec),
            "slices": [name for name in SLICES if rec["extra_info"][f"slice_{name}"]],
        }
        metrics.append(row_metrics)
        if trace is not None:
            trace.append({**row_metrics, "pair_id": rec["pair_id"], "predicted_ledger": ledger,
                          "factor_deltas": result["factor_deltas"]})
    return {name: cluster_metrics([m for m in metrics if name == "overall" or name in m["slices"]])
            for name in ("overall", *SLICES)}


def run_baselines(train_pq: Path, test_pq: Path, out_json: Path,
                  out_trace: Path | None = None) -> Dict[str, Dict[str, float]]:
    train_recs = load_split_records(train_pq)
    test_recs = load_split_records(test_pq)

    label_counts: Dict[str, Counter] = defaultdict(Counter)
    global_counts: Counter = Counter()
    X_texts, y_cats = [], []

    for rec in train_recs:
        for r in rec["gt_prev_full"] + rec["gt_curr_full"]:
            nl = normalize_label(r["label"])
            cat = r["gt_category"]
            label_counts[nl][cat] += 1
            global_counts[cat] += 1
            X_texts.append(nl)
            y_cats.append(cat)

    majority_cat = global_counts.most_common(1)[0][0]
    exact_lexicon = {nl: cnt.most_common(1)[0][0] for nl, cnt in label_counts.items()}

    # B0a: Exact normalized dictionary (fallback to majority class on unseen labels)
    exact, linear = "B0a_Exact_Lexicon", "B0b_CharWord_TFIDF_Linear"
    exact_trace = [] if out_trace else None
    linear_trace = [] if out_trace else None
    b0a_res = evaluate_predictions(test_recs,
                                   lambda raw_lbl: exact_lexicon.get(normalize_label(raw_lbl), majority_cat),
                                   exact_trace)

    # B0b: Word + Char n-gram TF-IDF + LogisticRegression
    vec = FeatureUnion([
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2)),
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2)),
    ])
    X_tr = vec.fit_transform(X_texts)
    clf = LogisticRegression(max_iter=1000, C=2.0)
    clf.fit(X_tr, y_cats)

    # Batch cache predictions for unique test strings
    unique_test_lbls = sorted({
        r["label"] for rec in test_recs for r in (rec["gt_prev_full"] + rec["gt_curr_full"])
    })
    norm_test_lbls = [normalize_label(s) for s in unique_test_lbls]
    preds = clf.predict(vec.transform(norm_test_lbls))
    pred_cache = dict(zip(unique_test_lbls, preds))

    b0b_res = evaluate_predictions(test_recs, lambda raw_lbl: pred_cache[raw_lbl], linear_trace)

    summary = {exact: b0a_res, linear: b0b_res}
    if out_trace:
        out_trace.parent.mkdir(parents=True, exist_ok=True)
        with out_trace.open("x", encoding="utf-8") as output:
            for name, rows in ((exact, exact_trace), (linear, linear_trace)):
                for row in rows:
                    output.write(json.dumps({"arm": name, **row}, ensure_ascii=False, allow_nan=False) + "\n")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-parquet", type=Path, default=Path("data/verl_etr/ledger_pot_train.parquet"))
    ap.add_argument("--test-parquet", type=Path, default=Path("data/verl_etr/ledger_pot_test.parquet"))
    ap.add_argument("--out-json", type=Path, default=Path("outputs/b0_baselines.json"))
    ap.add_argument("--out-trace-jsonl", type=Path)
    args = ap.parse_args()
    run_baselines(args.train_parquet, args.test_parquet, args.out_json, args.out_trace_jsonl)
