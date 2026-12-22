"""
Innovation 3: IPAC (Invariant-Pruned Accounting Consensus) Test-Time Scaling
& Company-CIK 1,000-Iteration Cluster Bootstrap 95% Confidence Intervals.
"""
from collections import Counter
from typing import Any, Dict, List, Tuple

import numpy as np

from src.ledger_reward import (
    compute_evidence_f1,
    execute_ledger_kernel,
    rank_top2_drivers,
    top2_exact_match_score,
)


def select_ipac_consensus(
    rollouts: List[str],
    prev_rows: List[Dict[str, Any]],
    curr_rows: List[Dict[str, Any]],
    allowed_categories: List[str],
    headline_delta_pp: float,
) -> Dict[str, Any]:
    """
    1. Label-Free Invariant Pruning: filter rollouts keeping ONLY G_acct(tau) == 1.0
       (exact row partition + headline conservation).
    2. Minimum Bayes Risk (MBR) Consensus in L1 attribution vector space:
       tau* = argmin_{m in S_valid} sum_{j in S_valid} ||Delta c^(m) - Delta c^(j)||_1.
    """
    parsed_all = [
        execute_ledger_kernel(r_str, prev_rows, curr_rows, allowed_categories, headline_delta_pp)
        for r_str in rollouts
    ]
    return select_parsed_ipac(parsed_all, allowed_categories)


def select_parsed_ipac(parsed_all, allowed_categories):
    valid_candidates = [p for p in parsed_all if p["g_acct"] == 1.0]
    pool = valid_candidates if len(valid_candidates) > 0 else [p for p in parsed_all if p["valid_format"]]
    if not pool:
        return parsed_all[0]

    if len(pool) == 1:
        return pool[0]

    vecs = np.array(
        [[p["factor_deltas"][c] for c in allowed_categories] for p in pool],
        dtype=np.float64,
    )
    # Pairwise L1 distance matrix: shape (M, M)
    l1_dist = np.abs(vecs[:, None, :] - vecs[None, :, :]).sum(axis=-1)
    best_idx = int(np.argmin(l1_dist.sum(axis=1)))
    chosen = dict(pool[best_idx])
    chosen["ipac_valid_ratio"] = len(valid_candidates) / len(parsed_all)
    return chosen


def select_naive_majority_vote(
    rollouts: List[str],
    prev_rows: List[Dict[str, Any]],
    curr_rows: List[Dict[str, Any]],
    allowed_categories: List[str],
    headline_delta_pp: float,
) -> Dict[str, Any]:
    """Baseline Test-Time Scaling: Naive Top-2 tuple majority voting without G_acct pruning."""
    parsed_all = [
        execute_ledger_kernel(r_str, prev_rows, curr_rows, allowed_categories, headline_delta_pp)
        for r_str in rollouts
    ]
    return select_parsed_majority(parsed_all)


def select_parsed_majority(parsed_all):
    signatures = []
    for idx, p in enumerate(parsed_all):
        t2 = rank_top2_drivers(p["factor_deltas"])
        sig = tuple((x[0], x[1]) for x in t2)
        signatures.append((sig, idx))
    top_sig = Counter(s for s, _ in signatures).most_common(1)[0][0]
    for sig, idx in signatures:
        if sig == top_sig:
            return parsed_all[idx]
    return parsed_all[0]


def company_cluster_bootstrap_ci(
    company_ids: List[str],
    scores: List[float],
    n_boot: int = 1000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """
    Resample unique company CIKs with replacement (preserving intra-company serial correlation)
    and return (point_mean, ci_low_2.5%, ci_high_97.5%).
    """
    rng = np.random.default_rng(seed)
    by_cik: Dict[str, List[float]] = {}
    for cik, sc in zip(company_ids, scores):
        by_cik.setdefault(str(cik), []).append(float(sc))

    unique_ciks = np.array(sorted(by_cik.keys()))
    point_est = float(np.mean(scores))
    boot_means = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        sampled_ciks = rng.choice(unique_ciks, size=len(unique_ciks), replace=True)
        total_sum = 0.0
        total_cnt = 0
        for c in sampled_ciks:
            vals = by_cik[c]
            total_sum += sum(vals)
            total_cnt += len(vals)
        boot_means[b] = total_sum / max(1, total_cnt)

    low, high = np.percentile(boot_means, [2.5, 97.5])
    return point_est, float(low), float(high)
