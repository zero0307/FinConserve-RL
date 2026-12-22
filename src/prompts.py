"""Prompt templates for FinConserve-RL (Constrained Ledger-PoT) and Baselines."""
import json
from typing import Dict, List, Any


def format_reconciliation_table(year: int, rows: List[Dict[str, Any]]) -> str:
    lines = [f"=== Fiscal Year {year} Tax Rate Reconciliation Adjustments ==="]
    lines.append("row_id | line_number | raw_disclosure_label | rate_contribution_pp")
    lines.append("-" * 76)
    for r in rows:
        lines.append(
            f"{r['row_id']} | {r.get('line_num', '-')} | {r['label']} | {r['value_pp']:+.4f}"
        )
    return "\n".join(lines)


def build_ledger_pot_prompt(
    prev_year: int,
    curr_year: int,
    prev_rows: List[Dict[str, Any]],
    curr_rows: List[Dict[str, Any]],
    headline_delta_pp: float,
    categories: List[str],
) -> List[Dict[str, str]]:
    """Construct chat messages for Constrained Dual-Period Ledger-PoT (M1 / M2)."""
    cat_str = ", ".join(categories)
    prev_tbl = format_reconciliation_table(prev_year, prev_rows)
    curr_tbl = format_reconciliation_table(curr_year, curr_rows)

    system_msg = (
        "You are a quantitative financial accounting reasoning agent. "
        "Given two consecutive years of corporate effective tax rate (ETR) reconciliation adjustments, "
        "align every adjustment line item from both years into the canonical economic factor taxonomy.\n\n"
        "STRICT ACCOUNTING CONSERVATION RULES:\n"
        "1. Every single row_id from both years MUST be assigned to exactly one category from the allowed taxonomy (no omitted rows, no duplicate row_ids, no invented row_ids).\n"
        "2. Do NOT perform floating-point arithmetic in the final output; our deterministic accounting kernel will sum original precision values from your ledger mapping.\n"
        "3. Use cross-year context, phrasing similarity, sign semantics, and residual balance cues to resolve custom company labels, renamed lines, and split/merged items.\n"
        f"4. Allowed categories: [{cat_str}]\n\n"
        "OUTPUT FORMAT:\n"
        "First reason concisely inside <think>...</think>. "
        "Then emit ONLY valid JSON inside <ledger>...</ledger> following this exact schema:\n"
        '<ledger>{"prev": [{"row_id": "P1", "category": "CATEGORY_NAME"}], '
        '"curr": [{"row_id": "C1", "category": "CATEGORY_NAME"}]}</ledger>'
    )

    user_msg = (
        f"{prev_tbl}\n\n{curr_tbl}\n\n"
        f"Total YoY Reconciled Adjustment Change (Curr - Prev): {headline_delta_pp:+.4f} percentage points.\n"
        "Map all rows from both years into the allowed taxonomy inside <ledger>...</ledger>."
    )
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]


def build_free_cot_prompt(
    prev_year: int,
    curr_year: int,
    prev_rows: List[Dict[str, Any]],
    curr_rows: List[Dict[str, Any]],
    headline_delta_pp: float,
    categories: List[str],
) -> List[Dict[str, str]]:
    """Construct chat messages for Standard Free-Text CoT Outcome-RLVR (B1 / B3)."""
    cat_str = ", ".join(categories)
    prev_tbl = format_reconciliation_table(prev_year, prev_rows)
    curr_tbl = format_reconciliation_table(curr_year, curr_rows)

    system_msg = (
        "You are a financial analyst. Read two consecutive years of ETR reconciliation adjustments, "
        "compute each economic factor's YoY contribution change (in percentage points, Curr minus Prev), "
        "and identify the top 2 drivers by absolute contribution magnitude.\n"
        f"Allowed categories: [{cat_str}]\n\n"
        "First reason step-by-step inside <think>...</think>, then output JSON inside <answer>...</answer>:\n"
        '<answer>{"top2": [{"category": "CAT1", "direction": "increase|decrease", "delta_pp": 1.23}, '
        '{"category": "CAT2", "direction": "increase|decrease", "delta_pp": -0.85}], '
        '"factor_deltas": {"CAT1": 1.23, "CAT2": -0.85}, '
        '"evidence_rows": {"prev": ["P1"], "curr": ["C1"]}}</answer>'
    )
    user_msg = (
        f"{prev_tbl}\n\n{curr_tbl}\n\n"
        f"Total YoY Reconciled Adjustment Change (Curr - Prev): {headline_delta_pp:+.4f} percentage points."
    )
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]


def build_single_row_prompt(row: Dict[str, Any], categories: List[str]) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": (
            "Classify this single effective tax rate reconciliation adjustment. "
            f"Choose exactly one category from: {', '.join(categories)}. "
            "Return only the category name."
        )},
        {"role": "user", "content": f"{row['label']} | {row['value_pp']:+.4f} percentage points"},
    ]
