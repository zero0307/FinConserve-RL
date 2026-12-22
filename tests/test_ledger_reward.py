"""
Unit Tests for FinConserve-RL Accounting Kernel, Apple FY2024-FY2025 (-8.66 pp) Case,
Cancellation Reward-Hacking Prevention, IPAC Consensus, and CIK Cluster Bootstrap.
"""
import json
from unittest.mock import patch
import math
import unittest

from src.eval_ipac_bootstrap import company_cluster_bootstrap_ci, select_ipac_consensus
from src.ledger_reward import compute_score, execute_ledger_kernel


class TestFinConserveRL(unittest.TestCase):
    def setUp(self):
        # Apple FY2024 vs FY2025 realistic ETR reconciliation test fixture:
        # Headline ETR dropped ~8.5 pp (from 24.1% to 15.6%, statutory 21.0% -> adj +3.10 pp to -5.40 pp, delta = -8.50 pp)
        # EU State Aid went from +8.30 pp to -0.365 pp -> YoY contribution = -8.665 pp (~ -8.66 pp)
        self.categories = [
            "STATE_AND_LOCAL_TAX",
            "FOREIGN_RATE_DIFFERENTIAL",
            "EU_STATE_AID_SETTLEMENT",
            "TAX_CREDITS_AND_R_D",
            "SHARE_BASED_COMPENSATION",
            "OTHER_ADJUSTMENTS",
        ]
        self.prev_rows = [
            {"row_id": "P1", "line_num": 1, "label": "State taxes, net of federal effect", "value_pp": 0.90},
            {"row_id": "P2", "line_num": 2, "label": "Earnings of foreign subsidiaries", "value_pp": -2.80},
            {"row_id": "P3", "line_num": 3, "label": "European Commission State Aid decision", "value_pp": 8.30},
            {"row_id": "P4", "line_num": 4, "label": "Research and development tax credits", "value_pp": -1.80},
            {"row_id": "P5", "line_num": 5, "label": "Share-based compensation", "value_pp": -1.60},
            {"row_id": "P6", "line_num": 6, "label": "Other", "value_pp": 0.10},
        ]
        self.curr_rows = [
            {"row_id": "C1", "line_num": 1, "label": "State and local income taxes", "value_pp": 1.15},
            {"row_id": "C2", "line_num": 2, "label": "Foreign earnings taxed at different rates", "value_pp": -2.10},
            {"row_id": "C3", "line_num": 3, "label": "State Aid decision adjustment", "value_pp": -0.365},
            {"row_id": "C4", "line_num": 4, "label": "R&D credit", "value_pp": -1.95},
            {"row_id": "C5", "line_num": 5, "label": "Stock-based compensation windfall", "value_pp": -2.235},
            {"row_id": "C6", "line_num": 6, "label": "Miscellaneous items", "value_pp": 0.10},
        ]
        self.gt_deltas = {
            "STATE_AND_LOCAL_TAX": 0.25,
            "FOREIGN_RATE_DIFFERENTIAL": 0.70,
            "EU_STATE_AID_SETTLEMENT": -8.665,
            "TAX_CREDITS_AND_R_D": -0.15,
            "SHARE_BASED_COMPENSATION": -0.635,
            "OTHER_ADJUSTMENTS": 0.00,
        }
        self.headline_delta_pp = sum(self.gt_deltas.values())  # -8.50 pp
        self.gt = {
            "allowed_categories": self.categories,
            "prev_rows": self.prev_rows,
            "curr_rows": self.curr_rows,
            "headline_delta_pp": self.headline_delta_pp,
            "gt_factor_deltas": self.gt_deltas,
            "gt_evidence_rows": {"prev": ["P2", "P3"], "curr": ["C2", "C3"]},
        }

    def test_apple_case_perfect_conservation(self):
        gold_solution = (
            "<think>Mapping FY24 and FY25 Apple reconciliation lines.</think>"
            "<ledger>" + json.dumps({
                "prev": [
                    {"row_id": "P1", "category": "STATE_AND_LOCAL_TAX"},
                    {"row_id": "P2", "category": "FOREIGN_RATE_DIFFERENTIAL"},
                    {"row_id": "P3", "category": "EU_STATE_AID_SETTLEMENT"},
                    {"row_id": "P4", "category": "TAX_CREDITS_AND_R_D"},
                    {"row_id": "P5", "category": "SHARE_BASED_COMPENSATION"},
                    {"row_id": "P6", "category": "OTHER_ADJUSTMENTS"},
                ],
                "curr": [
                    {"row_id": "C1", "category": "STATE_AND_LOCAL_TAX"},
                    {"row_id": "C2", "category": "FOREIGN_RATE_DIFFERENTIAL"},
                    {"row_id": "C3", "category": "EU_STATE_AID_SETTLEMENT"},
                    {"row_id": "C4", "category": "TAX_CREDITS_AND_R_D"},
                    {"row_id": "C5", "category": "SHARE_BASED_COMPENSATION"},
                    {"row_id": "C6", "category": "OTHER_ADJUSTMENTS"},
                ],
            }) + "</ledger>"
        )
        res = compute_score("pwbm", gold_solution, self.gt, {"reward_mode": "finconserve_full"})
        self.assertEqual(res["top2_em"], 1.0)
        self.assertEqual(res["acvr"], 0.0)
        self.assertAlmostEqual(res["mae_pp"], 0.0, places=7)
        self.assertEqual(res["evidence_f1"], 1.0)
        self.assertGreater(res["score"], 1.0)  # Boosted by omega(x) > 1

    def test_omitted_row_triggers_hard_gate(self):
        # Omitting P6 ("Other") violates Exact Partition -> bounded coverage reward in full mode
        incomplete_solution = "<ledger>" + json.dumps({
            "prev": [
                {"row_id": "P1", "category": "STATE_AND_LOCAL_TAX"},
                {"row_id": "P2", "category": "FOREIGN_RATE_DIFFERENTIAL"},
                {"row_id": "P3", "category": "EU_STATE_AID_SETTLEMENT"},
                {"row_id": "P4", "category": "TAX_CREDITS_AND_R_D"},
                {"row_id": "P5", "category": "SHARE_BASED_COMPENSATION"},
            ],
            "curr": [
                {"row_id": "C1", "category": "STATE_AND_LOCAL_TAX"},
                {"row_id": "C2", "category": "FOREIGN_RATE_DIFFERENTIAL"},
                {"row_id": "C3", "category": "EU_STATE_AID_SETTLEMENT"},
                {"row_id": "C4", "category": "TAX_CREDITS_AND_R_D"},
                {"row_id": "C5", "category": "SHARE_BASED_COMPENSATION"},
                {"row_id": "C6", "category": "OTHER_ADJUSTMENTS"},
            ],
        }) + "</ledger>"
        res_gated = compute_score("pwbm", incomplete_solution, self.gt, {"reward_mode": "finconserve_full"})
        res_ungated = compute_score("pwbm", incomplete_solution, self.gt, {"reward_mode": "ablation_no_gate"})
        self.assertAlmostEqual(res_gated["score"], 0.05 + 0.10 * 11 / 12)
        self.assertLessEqual(res_gated["score"], 0.15)
        self.assertGreaterEqual(res_ungated["score"], 0.20)
        self.assertEqual(res_gated["acvr"], 1.0)
        self.assertGreater(res_ungated["score"], 0.8)

    def test_reward_mode_environment_overrides_payload(self):
        gt = dict(self.gt, reward_mode="free_cot_outcome")
        empty = '<ledger>{"prev":[],"curr":[]}</ledger>'
        with patch.dict("os.environ", {"FINCONSERVE_REWARD_MODE": "finconserve_full"}):
            self.assertEqual(compute_score("pwbm", empty, gt, {"reward_mode": "free_cot_outcome"})["score"], 0.05)
            self.assertEqual(compute_score("pwbm", "invalid JSON", gt)["score"], 0.0)
        with patch.dict("os.environ", {"FINCONSERVE_REWARD_MODE": ""}):
            self.assertEqual(compute_score("pwbm", empty, gt)["score"], 0.0)
            self.assertEqual(compute_score("pwbm", empty, gt, {"reward_mode": "finconserve_full"})["score"], 0.05)

    def test_coverage_counts_valid_unique_rows_after_bad_entries(self):
        solution = '<ledger>{"prev":[{"row_id":"P1","category":"BAD"},' \
                   '{"row_id":"P2","category":"FOREIGN_RATE_DIFFERENTIAL"}], "curr":[]}</ledger>'
        result = compute_score("pwbm", solution, self.gt)
        self.assertAlmostEqual(result["score"], 0.05 + 0.10 / 12)

    def test_ipac_prunes_non_conservative_majority(self):
        # 3 corrupted rollouts (majority) vs 2 valid conservative rollouts -> IPAC picks the valid consensus!
        bad_rollout = "<ledger>" + json.dumps({"prev": [{"row_id": "P3", "category": "OTHER_ADJUSTMENTS"}], "curr": []}) + "</ledger>"
        good_rollout = "<ledger>" + json.dumps({
            "prev": [
                {"row_id": "P1", "category": "STATE_AND_LOCAL_TAX"},
                {"row_id": "P2", "category": "FOREIGN_RATE_DIFFERENTIAL"},
                {"row_id": "P3", "category": "EU_STATE_AID_SETTLEMENT"},
                {"row_id": "P4", "category": "TAX_CREDITS_AND_R_D"},
                {"row_id": "P5", "category": "SHARE_BASED_COMPENSATION"},
                {"row_id": "P6", "category": "OTHER_ADJUSTMENTS"},
            ],
            "curr": [
                {"row_id": "C1", "category": "STATE_AND_LOCAL_TAX"},
                {"row_id": "C2", "category": "FOREIGN_RATE_DIFFERENTIAL"},
                {"row_id": "C3", "category": "EU_STATE_AID_SETTLEMENT"},
                {"row_id": "C4", "category": "TAX_CREDITS_AND_R_D"},
                {"row_id": "C5", "category": "SHARE_BASED_COMPENSATION"},
                {"row_id": "C6", "category": "OTHER_ADJUSTMENTS"},
            ],
        }) + "</ledger>"
        chosen = select_ipac_consensus(
            [bad_rollout, bad_rollout, bad_rollout, good_rollout, good_rollout],
            self.prev_rows, self.curr_rows, self.categories, self.headline_delta_pp
        )
        self.assertEqual(chosen["g_acct"], 1.0)
        self.assertAlmostEqual(chosen["factor_deltas"]["EU_STATE_AID_SETTLEMENT"], -8.665, places=6)

    def test_cluster_bootstrap(self):
        ciks = ["0001"] * 4 + ["0002"] * 4 + ["0003"] * 4
        scores = [1.0] * 4 + [0.5] * 4 + [0.0] * 4
        mean, lo, hi = company_cluster_bootstrap_ci(ciks, scores, n_boot=200)
        self.assertAlmostEqual(mean, 0.5, places=6)
        self.assertLessEqual(lo, mean)
        self.assertGreaterEqual(hi, mean)


if __name__ == "__main__":
    unittest.main()
