"""
FinConserve-RL Core Engine:
1. Constrained Dual-Period Ledger Parser & Deterministic float64 Accounting Kernel
2. Endogenous Accounting Conservation Gate (G_acct: Exact Partition + Headline Conservation)
3. Dense Full-Vector Attribution Reward (R_vec) + Top-2 Driver Exact Match Reward (R_top2)
4. Cancellation-Aware Advantage Weighting (omega(x) = 1 + eta * ln(1 + kappa(x)))
Directly compatible with verl custom_reward_function interface: compute_score(...)
"""
import json
import math
import os
import re
from typing import Any, Dict, List, Optional, Tuple

LEDGER_PATTERN = re.compile(r"<ledger>\s*(\{.*?\})\s*</ledger>", re.DOTALL)
ANSWER_PATTERN = re.compile(r"<answer>\s*(\{.*?\})\s*</answer>", re.DOTALL)


def _unique_json_object(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    obj: Dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key}")
        obj[key] = value
    return obj


def compute_cancellation_index(
    gt_factor_deltas: Dict[str, float], headline_delta_pp: float, delta: float = 0.25
) -> float:
    """kappa(x) = sum_k |Delta c_k^*| / (|Delta Y| + delta)."""
    gross_variation = sum(abs(float(v)) for v in gt_factor_deltas.values())
    return gross_variation / (abs(float(headline_delta_pp)) + delta)


def rank_top2_drivers(factor_deltas: Dict[str, float], eps: float = 1e-9) -> List[Tuple[str, str, float]]:
    """
    Deterministic Top-2 ranking in original float64 precision before display rounding.
    Tie-breaking rule (fixed prior to evaluation): sort by (-abs(val), category_name).
    """
    items = []
    for cat, val in factor_deltas.items():
        v = float(val)
        if abs(v) <= eps:
            direction = "flat"
        elif v > 0:
            direction = "increase"
        else:
            direction = "decrease"
        items.append((cat, direction, v))
    items.sort(key=lambda x: (-abs(x[2]), x[0]))
    return items[:2]


def top2_exact_match_score(
    pred_factor_deltas: Dict[str, float], gt_factor_deltas: Dict[str, float]
) -> Tuple[float, float]:
    """
    Returns:
      - strict_em (0.0 or 1.0): Both Top-1 and Top-2 match in category AND sign direction.
      - shaped_top2 (0.0, 0.5, or 1.0): Partial credit for RL exploration.
    """
    pred_top2 = rank_top2_drivers(pred_factor_deltas)
    gt_top2 = rank_top2_drivers(gt_factor_deltas)
    if len(pred_top2) < 2 or len(gt_top2) < 2:
        return 0.0, 0.0

    hit1 = (pred_top2[0][0] == gt_top2[0][0]) and (pred_top2[0][1] == gt_top2[0][1])
    hit2 = (pred_top2[1][0] == gt_top2[1][0]) and (pred_top2[1][1] == gt_top2[1][1])

    # Handle exact ties in ground truth gracefully if |gt[1]| == |gt[2]|
    strict = 1.0 if (hit1 and hit2) else 0.0
    shaped = 0.5 * float(hit1) + 0.5 * float(hit2)
    return strict, shaped


def execute_ledger_kernel(
    solution_str: str,
    prev_rows: List[Dict[str, Any]],
    curr_rows: List[Dict[str, Any]],
    allowed_categories: List[str],
    headline_delta_pp: float,
    conservation_tol_pp: float = 1e-4,
) -> Dict[str, Any]:
    """
    Parse <ledger>...</ledger> and run float64 deterministic accounting aggregation.
    Checks endogenous G_acct without touching ground-truth category labels!
    """
    match = LEDGER_PATTERN.search(solution_str)
    if not match:
        return {
            "valid_format": False,
            "exact_partition": False,
            "headline_conserved": False,
            "g_acct": 0.0,
            "factor_deltas": {c: 0.0 for c in allowed_categories},
            "pred_evidence_rows": {"prev": [], "curr": []},
            "error": "missing_ledger_tag",
        }

    try:
        payload = json.loads(match.group(1), object_pairs_hook=_unique_json_object)
    except Exception:
        return {
            "valid_format": False,
            "exact_partition": False,
            "headline_conserved": False,
            "g_acct": 0.0,
            "factor_deltas": {c: 0.0 for c in allowed_categories},
            "pred_evidence_rows": {"prev": [], "curr": []},
            "error": "invalid_json",
        }

    allowed_set = set(allowed_categories)
    prev_lookup = {str(r["row_id"]): float(r["value_pp"]) for r in prev_rows}
    curr_lookup = {str(r["row_id"]): float(r["value_pp"]) for r in curr_rows}

    def _parse_side(raw_side: Any, ref_lookup: Dict[str, float]) -> Tuple[bool, Dict[str, str]]:
        mapping: Dict[str, str] = {}
        seen = set()
        valid = True
        if isinstance(raw_side, list):
            entries = []
            for entry in raw_side:
                if not isinstance(entry, dict):
                    valid = False
                    continue
                entries.append((entry.get("row_id", ""), entry.get("category", "")))
        elif isinstance(raw_side, dict):
            entries = raw_side.items()
        else:
            return False, mapping

        for raw_id, raw_category in entries:
            rid, cat = str(raw_id), str(raw_category)
            if rid in seen:
                mapping.pop(rid, None)
                valid = False
            elif rid not in ref_lookup or cat not in allowed_set:
                valid = False
            else:
                mapping[rid] = cat
            seen.add(rid)
        return valid and mapping.keys() == ref_lookup.keys(), mapping

    prev_exact, prev_map = _parse_side(payload.get("prev", []), prev_lookup)
    curr_exact, curr_map = _parse_side(payload.get("curr", []), curr_lookup)

    # Aggregate in float64 even if partial (to support w/o G_acct ablation)
    factor_prev = {c: 0.0 for c in allowed_categories}
    factor_curr = {c: 0.0 for c in allowed_categories}
    cat_rows_prev = {c: [] for c in allowed_categories}
    cat_rows_curr = {c: [] for c in allowed_categories}

    for rid, cat in prev_map.items():
        if rid in prev_lookup and cat in allowed_set:
            factor_prev[cat] += prev_lookup[rid]
            cat_rows_prev[cat].append(rid)

    for rid, cat in curr_map.items():
        if rid in curr_lookup and cat in allowed_set:
            factor_curr[cat] += curr_lookup[rid]
            cat_rows_curr[cat].append(rid)

    factor_deltas = {c: factor_curr[c] - factor_prev[c] for c in allowed_categories}
    total_pred_delta = sum(factor_deltas.values())
    headline_err = abs(total_pred_delta - float(headline_delta_pp))

    exact_partition = bool(prev_exact and curr_exact)
    headline_conserved = bool(headline_err <= conservation_tol_pp)
    g_acct = 1.0 if (exact_partition and headline_conserved) else 0.0

    top2 = rank_top2_drivers(factor_deltas)
    top2_cats = [x[0] for x in top2]
    ev_prev = sorted({r for c in top2_cats for r in cat_rows_prev.get(c, [])})
    ev_curr = sorted({r for c in top2_cats for r in cat_rows_curr.get(c, [])})

    return {
        "valid_format": True,
        "exact_partition": exact_partition,
        "headline_conserved": headline_conserved,
        "headline_err_pp": headline_err,
        "g_acct": g_acct,
        "row_cov": (len(prev_map) + len(curr_map)) / max(1, len(prev_lookup) + len(curr_lookup)),
        "factor_deltas": factor_deltas,
        "pred_evidence_rows": {"prev": ev_prev, "curr": ev_curr},
        "prev_map": prev_map,
        "curr_map": curr_map,
        "error": None,
    }


def evaluate_free_cot_output(
    solution_str: str,
    allowed_categories: List[str],
    headline_delta_pp: float,
    acvr_tol_pp: float = 0.05,
) -> Dict[str, Any]:
    """Parse <answer>...</answer> for Standard Free-Text CoT baselines (B1 / B3)."""
    match = ANSWER_PATTERN.search(solution_str)
    if not match:
        return {
            "valid_format": False,
            "g_acct": 0.0,
            "acvr_violated": 1.0,
            "factor_deltas": {c: 0.0 for c in allowed_categories},
            "pred_evidence_rows": {"prev": [], "curr": []},
        }
    try:
        payload = json.loads(match.group(1))
    except Exception:
        return {
            "valid_format": False,
            "g_acct": 0.0,
            "acvr_violated": 1.0,
            "factor_deltas": {c: 0.0 for c in allowed_categories},
            "pred_evidence_rows": {"prev": [], "curr": []},
        }

    factor_deltas = {c: 0.0 for c in allowed_categories}
    raw_fd = payload.get("factor_deltas", {})
    if isinstance(raw_fd, dict):
        for k, v in raw_fd.items():
            if k in factor_deltas:
                try:
                    value = float(v)
                    if math.isfinite(value):
                        factor_deltas[k] = value
                except (TypeError, ValueError):
                    pass

    # Fallback if model only filled top2 list
    if all(abs(v) < 1e-12 for v in factor_deltas.values()) and isinstance(payload.get("top2"), list):
        for item in payload["top2"]:
            if isinstance(item, dict) and item.get("category") in factor_deltas:
                try:
                    value = float(item.get("delta_pp", 0.0))
                    if math.isfinite(value):
                        factor_deltas[item["category"]] = value
                except (TypeError, ValueError):
                    pass

    headline_err = abs(sum(factor_deltas.values()) - float(headline_delta_pp))
    conserved = headline_err <= acvr_tol_pp
    ev = payload.get("evidence_rows", {})
    ev = ev if isinstance(ev, dict) else {}
    ev_prev = [str(x) for x in ev["prev"]] if isinstance(ev.get("prev"), list) else []
    ev_curr = [str(x) for x in ev["curr"]] if isinstance(ev.get("curr"), list) else []

    return {
        "valid_format": True,
        "g_acct": 1.0 if conserved else 0.0,
        "acvr_violated": 0.0 if conserved else 1.0,
        "headline_err_pp": headline_err,
        "factor_deltas": factor_deltas,
        "pred_evidence_rows": {"prev": ev_prev, "curr": ev_curr},
    }


def compute_evidence_f1(
    pred_ev: Dict[str, List[str]], gt_ev: Dict[str, List[str]]
) -> float:
    pred_set = {f"P:{r}" for r in pred_ev.get("prev", [])} | {f"C:{r}" for r in pred_ev.get("curr", [])}
    gt_set = {f"P:{r}" for r in gt_ev.get("prev", [])} | {f"C:{r}" for r in gt_ev.get("curr", [])}
    if not pred_set and not gt_set:
        return 1.0
    if not pred_set or not gt_set:
        return 0.0
    inter = len(pred_set & gt_set)
    return 2.0 * inter / (len(pred_set) + len(gt_set))


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, float]:
    """
    Unified verl reward entrypoint supporting FinConserve-RL (M2) and all ablations via mode flag.
    Modes supported in ground_truth['reward_mode'] or extra_info['reward_mode']:
      - 'finconserve_full'   : M2 (Ledger-PoT + G_acct + R_vec + R_top2 + Cancellation Weighting)
      - 'ablation_no_gate'   : M2 w/o G_acct (allows partial/non-conservative ledgers)
      - 'ablation_no_vec'    : M1 / M2 w/o R_vec (Ledger-PoT + G_acct + R_top2 only)
      - 'ablation_no_kappa'  : M2 w/o Cancellation Weighting (omega(x) = 1.0)
      - 'free_cot_outcome'   : B3 Standard Outcome-GRPO (Free-Text CoT + R_top2 only)
    Note: Set algorithm.norm_adv_by_std_in_grpo=False (Dr.GRPO mode) in verl so omega(x)
    scales policy gradients directly without std-normalization cancellation!
    """
    if isinstance(ground_truth, str):
        gt = json.loads(ground_truth)
    else:
        gt = ground_truth

    extra = extra_info or {}
    mode = (os.environ.get("FINCONSERVE_REWARD_MODE") or extra.get("reward_mode")
            or gt.get("reward_mode", "finconserve_full"))
    alpha = float(extra.get("alpha", 0.6))
    lam = float(extra.get("lambda_l1", 1.5))
    eta = float(extra.get("eta_kappa", 0.35))

    allowed_categories: List[str] = gt["allowed_categories"]
    gt_factor_deltas: Dict[str, float] = {
        c: float(gt["gt_factor_deltas"].get(c, 0.0)) for c in allowed_categories
    }
    headline_delta_pp = float(gt["headline_delta_pp"])
    gt_evidence = gt.get("gt_evidence_rows", {"prev": [], "curr": []})

    if mode == "free_cot_outcome":
        parsed = evaluate_free_cot_output(solution_str, allowed_categories, headline_delta_pp)
        if not parsed["valid_format"]:
            return {
                "score": 0.0,
                "top2_em": 0.0,
                "mae_pp": 10.0,
                "acvr": 1.0,
                "evidence_f1": 0.0,
            }
        strict_top2, shaped_top2 = top2_exact_match_score(parsed["factor_deltas"], gt_factor_deltas)
        mae_pp = sum(
            abs(parsed["factor_deltas"][c] - gt_factor_deltas[c]) for c in allowed_categories
        ) / max(1, len(allowed_categories))
        ev_f1 = compute_evidence_f1(parsed["pred_evidence_rows"], gt_evidence)
        # B3 rewards format + outcome Top-2 only
        score = 0.1 + 0.9 * shaped_top2
        return {
            "score": float(score),
            "top2_em": float(strict_top2),
            "mae_pp": float(mae_pp),
            "acvr": float(parsed["acvr_violated"]),
            "evidence_f1": float(ev_f1),
        }

    # Ledger-PoT family (M1, M2, and ablations)
    parsed = execute_ledger_kernel(
        solution_str=solution_str,
        prev_rows=gt["prev_rows"],
        curr_rows=gt["curr_rows"],
        allowed_categories=allowed_categories,
        headline_delta_pp=headline_delta_pp,
    )
    if not parsed["valid_format"]:
        return {
            "score": 0.0,
            "top2_em": 0.0,
            "mae_pp": 10.0,
            "acvr": 1.0,
            "evidence_f1": 0.0,
        }

    strict_top2, shaped_top2 = top2_exact_match_score(parsed["factor_deltas"], gt_factor_deltas)
    l1_err = sum(abs(parsed["factor_deltas"][c] - gt_factor_deltas[c]) for c in allowed_categories)
    l1_norm_denom = sum(abs(gt_factor_deltas[c]) for c in allowed_categories) + 0.10
    r_vec = math.exp(-lam * (l1_err / l1_norm_denom))
    mae_pp = l1_err / max(1, len(allowed_categories))
    acvr = 0.0 if (parsed["exact_partition"] and parsed["headline_err_pp"] <= 0.05) else 1.0
    ev_f1 = compute_evidence_f1(parsed["pred_evidence_rows"], gt_evidence)

    if mode == "ablation_no_vec":
        core_reward = shaped_top2
    else:
        core_reward = alpha * r_vec + (1.0 - alpha) * shaped_top2

    kappa = compute_cancellation_index(gt_factor_deltas, headline_delta_pp)
    omega = 1.0 if mode in ("ablation_no_kappa", "ablation_no_vec") else (1.0 + eta * math.log1p(kappa))

    if mode == "ablation_no_gate" or parsed["g_acct"] == 1.0:
        final_score = 0.20 + 0.80 * omega * core_reward
    else:
        final_score = min(0.15, 0.05 + 0.10 * parsed["row_cov"])
    return {
        "score": float(final_score),
        "top2_em": float(strict_top2),
        "mae_pp": float(mae_pp),
        "acvr": float(acvr),
        "evidence_f1": float(ev_f1),
    }
