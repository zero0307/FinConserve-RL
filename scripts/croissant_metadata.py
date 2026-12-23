"""Rebuild the Croissant descriptor and verify the released CSV records."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import mlcroissant as mlc
from mlcroissant._src.core.context import Context
from mlcroissant._src.core.rdf import make_context

ROOT = Path(__file__).resolve().parents[1]
DESCRIPTOR = ROOT / "croissant.json"
FILES = {
    "wharton_membership": ("splits/wharton.csv", 27558, "Adjacent fiscal years partitioned by issuer."),
    "transfer_membership": (
        "splits/transfer.csv",
        827,
        "Held-out numeric tracking and arithmetic questions.",
    ),
    "wharton_results": (
        "results/wharton.csv",
        1710,
        "Overall and diagnostic estimates for each model, stage and decoder.",
    ),
    "wharton_comparisons": (
        "results/paired.csv",
        60,
        "Paired differences using the same resampled companies.",
    ),
    "transfer_results": (
        "results/transfer.csv",
        177,
        "Zero-shot estimates and paired differences on external tasks.",
    ),
}
TEXT = {
    "dataset": "Source task or dataset.",
    "split": "Membership in train, val, or test. External cohorts are used only for evaluation.",
    "item_key": "SHA-256 of the task namespace and source pair or question identifier.",
    "cluster_key": "SHA-256 group key for the issuer or, in TAT-QA, the source table.",
    "stage": "Main comparison or fixed step 250 control.",
    "arm": "Model and training condition.",
    "rl_step": "Selected RL checkpoint step, empty for other methods.",
    "method": "Deterministic, greedy, majority vote, or invariant pruning and consensus.",
    "N": "Sample count for the stochastic decoder, empty otherwise.",
    "scope": "Overall or one of four overlapping diagnostics.",
    "comparison": "Left condition minus right condition.",
    "protocol": "Arithmetic accuracy or the specified Fin-RATE extraction rule.",
    "subset": "All eligible questions or the stratum defined by training company overlap.",
    "cluster": "Resampling unit.",
    "metric": "Scoring function used in this estimate.",
    "subtract": "Comparator arm for a difference, empty for a single arm.",
    "unit": "Percentage for an estimate or percentage points for a difference.",
}
INTEGERS = {
    "pairs": "Count of adjacent fiscal-year pairs.",
    "companies": "Number of distinct issuers.",
    "questions": "Number of eligible questions.",
    "clusters": "Number of distinct resampling units.",
}
MEASURES = {
    "top2_em_pct": "Ordered, signed top-two exact match in percent",
    "mae_pp": "Mean pair-level absolute error in percentage points",
    "median_ae_pp": "Median pair-level absolute error in percentage points",
    "acvr_pct": "Accounting constraint violation rate in percent",
    "evidence_f1_pct": "Evidence row F1 in percent",
    "point": "Transfer estimate in the stated unit",
    "lo95": "Lower endpoint of the transfer 95% cluster interval",
    "hi95": "Upper endpoint of the transfer 95% cluster interval",
}


def field_spec(name):
    if name in TEXT:
        return "Text", TEXT[name]
    if name in INTEGERS:
        return "Integer", INTEGERS[name]
    for suffix, prefix in [
        ("_lo95", "Lower 95% interval endpoint for "),
        ("_hi95", "Upper 95% interval endpoint for "),
    ]:
        if name.endswith(suffix):
            return "Float", prefix + MEASURES[name.removesuffix(suffix)].lower() + "."
    return "Float", MEASURES[name] + "."


def metadata():
    files, sets = [], []
    for key, (path, count, description) in FILES.items():
        f = ROOT / path
        with f.open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.reader(stream)
            columns = next(rows)
            if sum(1 for _ in rows) != count:
                raise ValueError(f"Unexpected row count for {path}")
        file_id = key + "_csv"
        files.append(
            {
                "@type": "cr:FileObject",
                "@id": file_id,
                "name": file_id,
                "description": description,
                "contentUrl": path,
                "encodingFormat": "text/csv",
                "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
            }
        )
        fields = []
        for col in columns:
            datatype, meaning = field_spec(col)
            fields.append(
                {
                    "@type": "cr:Field",
                    "@id": key + "/" + col,
                    "name": col,
                    "description": meaning,
                    "dataType": "sc:" + datatype,
                    "source": {"fileObject": {"@id": file_id}, "extract": {"column": col}},
                }
            )
        sets.append(
            {
                "@type": "cr:RecordSet",
                "@id": key,
                "name": key,
                "description": f"{description} {count:,} records.",
                "field": fields,
            }
        )
    return {
        "@context": make_context(Context()),
        "@type": "sc:Dataset",
        "conformsTo": "http://mlcommons.org/croissant/1.0",
        "name": "FinConserve-RL",
        "description": "Derived split identifiers and clustered evaluation statistics for financial attribution and cross-domain transfer. Source filings, QA content, predictions and model weights are excluded.",
        "creator": {"@type": "sc:Organization", "name": "FinConserve-RL contributors"},
        "version": "1.0.0",
        "datePublished": "2026-12-23",
        "license": "https://creativecommons.org/licenses/by/4.0/",
        "citeAs": "FinConserve-RL contributors (2026). FinConserve-RL split identifiers and evaluation statistics, version 1.0.0.",
        "keywords": ["tax reconciliation", "financial attribution", "cluster bootstrap"],
        "distribution": files,
        "recordSet": sets,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="Regenerate croissant.json before validation"
    )
    args = parser.parse_args()
    expected = metadata()
    if args.write:
        DESCRIPTOR.write_text(
            json.dumps(expected, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    if json.loads(DESCRIPTOR.read_text(encoding="utf-8")) != expected:
        raise ValueError("Descriptor differs from the current CSV schemas or digests")
    dataset = mlc.Dataset(jsonld=str(DESCRIPTOR))
    for key, (_, count, _) in FILES.items():
        actual = sum(1 for _ in dataset.records(record_set=key))
        if actual != count:
            raise ValueError(f"{key} has {actual} records, expected {count}")
        print(key, actual)


if __name__ == "__main__":
    main()
