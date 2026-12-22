"""
Adaptive Penn Wharton ETR Parquet -> verl Dataset Builder.
- Verifies SHA-256 checksum of official Penn Wharton Parquet (6,304,553 bytes).
- Dynamically detects column names from schema so server agent never hits KeyError.
- Applies exact Company CIK deterministic hash split: 10 buckets -> 7 train, 1 val, 2 test.
- Tags the 4 zero-manual-cost diagnostic slices on the unseen-company test set:
    1) unseen_lexicon   : >=1 adjustment row label never appeared in training split dictionary
    2) custom_tag       : >=1 company custom extension label
    3) high_cancellation: cancellation index kappa(x) >= 3.0
    4) structure_shift  : |M_t - M_{t-1}| >= 3 or label-set Jaccard similarity < 0.5
"""
import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.ledger_reward import compute_cancellation_index, rank_top2_drivers
from src.prompts import build_free_cot_prompt, build_ledger_pot_prompt

EXPECTED_SHA256 = "9e181bd756fe7f2ab8103d8a1b75a4aeddff65b8127cee336c4e388dd3ac55b5"


def verify_sha256(parquet_path: Path, strict: bool = False) -> str:
    h = hashlib.sha256()
    with open(parquet_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    digest = h.hexdigest()
    print(f"[DataCheck] File: {parquet_path} | Size: {parquet_path.stat().st_size:,} bytes | SHA256: {digest}")
    if digest != EXPECTED_SHA256:
        msg = f"SHA256 mismatch! Expected {EXPECTED_SHA256}, got {digest}"
        if strict:
            raise ValueError(msg)
        print(f"[WARN] {msg}")
    else:
        print("[DataCheck] Official Penn Wharton Parquet SHA-256 verified OK!")
    return digest


def normalize_label(text: str) -> str:
    s = str(text or "").strip().lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def cik_bucket(cik_val: Any) -> int:
    cik_norm = str(cik_val).strip().lstrip("0") or "0"
    digest = hashlib.md5(cik_norm.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % 10


def auto_resolve_columns(df_cols: List[str], override_map: Optional[Dict[str, str]] = None) -> Dict[str, Optional[str]]:
    """Heuristically resolve Wharton Parquet schema columns with explicit override support."""
    cols_lower = {c.lower(): c for c in df_cols}

    def pick(candidates: List[str]) -> Optional[str]:
        for cand in candidates:
            if cand.lower() in cols_lower:
                return cols_lower[cand.lower()]
        for cand in candidates:
            for cl, orig in cols_lower.items():
                if cand.lower() in cl:
                    return orig
        return None

    resolved = {
        "cik": pick(["cik", "company_cik", "entity_cik"]),
        "company_name": pick(["company_name", "entity_name", "conm", "registrant_name", "name"]),
        "fiscal_year": pick(["fiscal_year", "fyear", "tax_year", "year", "fy"]),
        "filing_id": pick(["accession_number", "adsh", "filing_id", "doc_id"]),
        "line_num": pick(["line_number", "line_num", "row_order", "seq", "order", "item_order"]),
        "raw_label": pick(["reported_label", "raw_label", "line_item", "disclosure_label", "label", "description"]),
        "category": pick(["category", "pwbm_category", "tax_category", "standardized_category", "group"]),
        "rate_contrib": pick(["c_rate", "rate_contribution", "etr_contribution", "contribution_pp", "rate_impact", "value_rate", "etr_effect", "rate"]),
        "is_statutory": pick(["is_statutory_anchor", "is_statutory", "statutory_flag", "is_stat_rate"]),
        "is_total": pick(["is_total", "is_effective_rate", "total_flag", "is_summary"]),
        "is_custom": pick(["custom", "is_custom", "custom_tag", "is_extension", "extension_flag"]),
        "confidence": pick(["confidence", "data_quality", "quality_tier", "label_confidence"]),
    }
    if override_map:
        resolved.update(override_map)
    print("[SchemaMap] Resolved columns:", json.dumps(resolved, indent=2))
    return resolved


def filter_published_filings(df: pd.DataFrame, col_map: Dict[str, Optional[str]]) -> pd.DataFrame:
    """Keep whole, usable PWBM reconciliations before dropping statutory anchors."""
    c_cik, c_fy, c_filing, c_label, c_cat, c_rate, c_anchor = (
        col_map.get(key) for key in ("cik", "fiscal_year", "filing_id", "raw_label",
                                      "category", "rate_contrib", "is_statutory")
    )
    required = [c_cik, c_fy, c_filing, c_label, c_cat, c_rate, c_anchor,
                "p_scope", "period_quarters", "consistency_status", "p_rate"]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Missing PWBM fields: {missing}")

    filing_keys = [c_cik, c_fy, c_filing]
    candidate = df.dropna(subset=filing_keys).copy()
    candidate[c_fy] = candidate[c_fy].astype(int)
    candidate[c_rate] = pd.to_numeric(candidate[c_rate], errors="coerce")
    parent = pd.to_numeric(candidate["p_rate"], errors="coerce")
    usable = (candidate["p_scope"].eq("consolidated")
              & candidate["period_quarters"].eq(4)
              & candidate["consistency_status"].eq("consistent")
              & np.isfinite(candidate[c_rate]) & np.isfinite(parent)
              & candidate[c_anchor].notna())
    for col in [c_filing, c_label, c_cat]:
        usable &= candidate[col].fillna("").astype(str).str.strip().ne("")
    candidate["_usable"] = usable
    candidate["_anchor"] = candidate[c_anchor].eq(True)
    candidate["_detail"] = ~candidate["_anchor"] & candidate[c_cat].ne("Federal")
    filings = candidate.groupby(filing_keys, sort=False)
    keep = filings["_usable"].transform("all") & filings["_anchor"].transform("any")
    keep &= filings["_detail"].transform("sum").ge(2)
    candidate = candidate[keep].copy()

    # An accession begins with a submission identifier. Use its two-digit year
    # and sequence for ordering within each company and fiscal year.
    filings_by_year = candidate[filing_keys].drop_duplicates()
    latest = (filings_by_year.sort_values(c_filing, key=lambda values: values.str.split("-").str[1:].str.join("-"),
                                        kind="stable")
              .drop_duplicates([c_cik, c_fy], keep="last"))
    eligible = candidate.merge(latest, on=filing_keys, how="inner", sort=False)
    print(f"[Cohort] {len(latest):,} company-years, {len(eligible):,} reconciled rows")
    work = eligible[eligible["_detail"]].copy()
    if "pre_label" in work and c_label != "pre_label":
        presentation = work["pre_label"].fillna("").astype(str).str.strip()
        work[c_label] = work[c_label].where(presentation.eq(""), presentation)
    return work


def build_pairs_from_dataframe(
    df: pd.DataFrame, col_map: Dict[str, Optional[str]]
) -> Tuple[List[Dict[str, Any]], List[str]]:
    work = filter_published_filings(df, col_map)
    c_cik, c_fy, c_lbl, c_cat, c_val, c_line, c_cust = (
        col_map.get(key) for key in ("cik", "fiscal_year", "raw_label", "category",
                                      "rate_contrib", "line_num", "is_custom")
    )
    # PWBM publishes decimal contributions. 0.01 equals one percentage point.
    work["_val_pp"] = work[c_val].astype(np.float64) * 100.0
    if c_line:
        work = work.sort_values([c_cik, c_fy, c_line], kind="stable")
    categories = sorted(work[c_cat].astype(str).unique().tolist())

    company_years: Dict[str, Dict[int, pd.DataFrame]] = {}
    for (cik, year), rows in work.groupby([c_cik, c_fy], sort=False):
        company_years.setdefault(str(cik), {})[int(year)] = rows

    pairs: List[Dict[str, Any]] = []
    for cik_v, by_year in sorted(company_years.items()):
        fys = sorted(by_year)
        bkt = cik_bucket(cik_v)
        split = "train" if bkt < 7 else ("val" if bkt == 7 else "test")

        for idx in range(len(fys) - 1):
            y_prev, y_curr = fys[idx], fys[idx + 1]
            if y_curr - y_prev != 1:
                continue
            g_prev = by_year[y_prev]
            g_curr = by_year[y_curr]

            prev_rows, curr_rows = [], []
            gt_prev = {cat: 0.0 for cat in categories}
            gt_curr = {cat: 0.0 for cat in categories}
            cat_ev_prev = {cat: [] for cat in categories}
            cat_ev_curr = {cat: [] for cat in categories}
            has_custom = False

            for i_r, (_, r) in enumerate(g_prev.iterrows(), start=1):
                rid = f"P{i_r}"
                cat = str(r[c_cat])
                val_pp = float(r["_val_pp"])
                cust_flag = bool(r[c_cust]) if (c_cust and c_cust in r and pd.notna(r[c_cust])) else False
                has_custom = has_custom or cust_flag
                prev_rows.append({
                    "row_id": rid,
                    "line_num": int(r[c_line]) if (c_line and c_line in r and pd.notna(r[c_line])) else i_r,
                    "label": str(r[c_lbl]),
                    "norm_label": normalize_label(str(r[c_lbl])),
                    "value_pp": val_pp,
                    "gt_category": cat,
                    "filing_id": r[col_map["filing_id"]],
                    "is_custom": cust_flag,
                })
                gt_prev[cat] += val_pp
                cat_ev_prev[cat].append(rid)

            for j_r, (_, r) in enumerate(g_curr.iterrows(), start=1):
                rid = f"C{j_r}"
                cat = str(r[c_cat])
                val_pp = float(r["_val_pp"])
                cust_flag = bool(r[c_cust]) if (c_cust and c_cust in r and pd.notna(r[c_cust])) else False
                has_custom = has_custom or cust_flag
                curr_rows.append({
                    "row_id": rid,
                    "line_num": int(r[c_line]) if (c_line and c_line in r and pd.notna(r[c_line])) else j_r,
                    "label": str(r[c_lbl]),
                    "norm_label": normalize_label(str(r[c_lbl])),
                    "value_pp": val_pp,
                    "gt_category": cat,
                    "filing_id": r[col_map["filing_id"]],
                    "is_custom": cust_flag,
                })
                gt_curr[cat] += val_pp
                cat_ev_curr[cat].append(rid)

            gt_deltas = {cat: gt_curr[cat] - gt_prev[cat] for cat in categories}
            headline_delta_pp = sum(gt_deltas.values())
            kappa = compute_cancellation_index(gt_deltas, headline_delta_pp)
            top2 = rank_top2_drivers(gt_deltas)
            top2_cats = [x[0] for x in top2]
            gt_ev = {
                "prev": sorted({rid for c in top2_cats for rid in cat_ev_prev[c]}),
                "curr": sorted({rid for c in top2_cats for rid in cat_ev_curr[c]}),
            }

            set_prev = {x["norm_label"] for x in prev_rows if x["norm_label"]}
            set_curr = {x["norm_label"] for x in curr_rows if x["norm_label"]}
            union_len = len(set_prev | set_curr)
            jaccard = (len(set_prev & set_curr) / union_len) if union_len > 0 else 1.0
            structure_shift = (abs(len(curr_rows) - len(prev_rows)) >= 3) or (jaccard < 0.5)

            pairs.append({
                "pair_id": f"{cik_v}_{y_prev}_{y_curr}",
                "cik": cik_v,
                "split": split,
                "prev_year": y_prev,
                "curr_year": y_curr,
                "prev_rows": prev_rows,
                "curr_rows": curr_rows,
                "headline_delta_pp": headline_delta_pp,
                "gt_factor_deltas": gt_deltas,
                "gt_evidence_rows": gt_ev,
                "kappa": kappa,
                "slice_custom_tag": has_custom,
                "slice_high_cancellation": bool(kappa >= 3.0),
                "slice_structure_shift": bool(structure_shift),
            })

    # Tag unseen_lexicon using ONLY training split normalized labels
    train_vocab = {
        r["norm_label"]
        for p in pairs if p["split"] == "train"
        for r in (p["prev_rows"] + p["curr_rows"])
    }
    for p in pairs:
        p["slice_unseen_lexicon"] = any(
            r["norm_label"] not in train_vocab for r in (p["prev_rows"] + p["curr_rows"])
        )

    return pairs, categories


def export_verl_parquets(pairs: List[Dict[str, Any]], categories: List[str], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "taxonomy.json").write_text(json.dumps(categories, indent=2), encoding="utf-8")

    for prompt_style in ["ledger_pot", "free_cot"]:
        for split in ["train", "val", "test"]:
            rows_out = []
            for p in pairs:
                if p["split"] != split:
                    continue
                clean_prev = [
                    {"row_id": r["row_id"], "line_num": r["line_num"], "label": r["label"], "value_pp": r["value_pp"]}
                    for r in p["prev_rows"]
                ]
                clean_curr = [
                    {"row_id": r["row_id"], "line_num": r["line_num"], "label": r["label"], "value_pp": r["value_pp"]}
                    for r in p["curr_rows"]
                ]
                if prompt_style == "ledger_pot":
                    msgs = build_ledger_pot_prompt(
                        p["prev_year"], p["curr_year"], clean_prev, clean_curr, p["headline_delta_pp"], categories
                    )
                else:
                    msgs = build_free_cot_prompt(
                        p["prev_year"], p["curr_year"], clean_prev, clean_curr, p["headline_delta_pp"], categories
                    )

                gt_obj = {
                    "pair_id": p["pair_id"],
                    "cik": p["cik"],
                    "allowed_categories": categories,
                    "prev_rows": clean_prev,
                    "curr_rows": clean_curr,
                    "gt_prev_full": p["prev_rows"],
                    "gt_curr_full": p["curr_rows"],
                    "headline_delta_pp": p["headline_delta_pp"],
                    "gt_factor_deltas": p["gt_factor_deltas"],
                    "gt_evidence_rows": p["gt_evidence_rows"],
                    "kappa": p["kappa"],
                }
                rows_out.append({
                    "data_source": "pwbm_etr_reconciliation",
                    "prompt": msgs,
                    "ability": "financial_attribution",
                    "reward_model": {
                        "style": "rule",
                        "ground_truth": json.dumps(gt_obj),
                    },
                    "extra_info": {
                        "pair_id": p["pair_id"],
                        "cik": p["cik"],
                        "split": split,
                        "kappa": p["kappa"],
                        "slice_unseen_lexicon": p["slice_unseen_lexicon"],
                        "slice_custom_tag": p["slice_custom_tag"],
                        "slice_high_cancellation": p["slice_high_cancellation"],
                        "slice_structure_shift": p["slice_structure_shift"],
                    },
                })
            out_file = out_dir / f"{prompt_style}_{split}.parquet"
            pd.DataFrame(rows_out).to_parquet(out_file, index=False)
            print(f"[Export] {out_file} -> {len(rows_out):,} pairs")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-parquet", type=Path, default=Path("data/pwbm/etr_published.parquet"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/verl_etr"))
    parser.add_argument("--col-map-json", type=str, default=None)
    parser.add_argument("--inspect-only", action="store_true")
    args = parser.parse_args()

    input_sha = verify_sha256(args.input_parquet, strict=True)
    parquet = pq.ParquetFile(args.input_parquet)
    print("\n[Parquet Schema]:\n", parquet.schema_arrow)
    if args.inspect_only:
        sample_df = next(parquet.iter_batches(batch_size=5)).to_pandas()
        print("\n[Sample 5 Rows]:\n", sample_df.to_string(index=False))
        auto_resolve_columns(list(sample_df.columns), json.loads(args.col_map_json) if args.col_map_json else None)
        return

    df = parquet.read().to_pandas()
    override = json.loads(args.col_map_json) if args.col_map_json else None
    col_map = auto_resolve_columns(list(df.columns), override)
    pairs, categories = build_pairs_from_dataframe(df, col_map)
    export_verl_parquets(pairs, categories, args.out_dir)
    cohort = {"source_sha256": input_sha, "pairs": len(pairs),
              "companies": len({p["cik"] for p in pairs}), "splits": {}}
    for split in ("train", "val", "test"):
        rows = [p for p in pairs if p["split"] == split]
        cohort["splits"][split] = {"pairs": len(rows), "companies": len({p["cik"] for p in rows})}
    (args.out_dir / "cohort.json").write_text(json.dumps(cohort, indent=2) + "\n")
    print(json.dumps(cohort, indent=2))


if __name__ == "__main__":
    main()
