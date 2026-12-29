"""Focused verification tests for Retailer R3 10-seed exact rational dual certificates."""
import json
from pathlib import Path
import unittest

S = Path("/data/home/aviyac/.copilot/session-state/40c993a5-37b7-4d59-a8c9-124ec57b96f4/files/retailer_r3_exact_duals_20261209/retailer_r3_exact_duals_summary.json")


class TestRetailerExactDuals(unittest.TestCase):
    def test_all_10_seeds_zero_violation_and_ordered(self):
        d = json.loads(S.read_text())
        self.assertEqual(d["n_seeds"], 10)
        self.assertTrue(d["all_exact_dual_violations_zero"])
        for r in d["rows"]:
            self.assertEqual(r["exact_dual_violation"], 0)
            self.assertLessEqual(abs(r["exact_minus_old_primal"]), 1e-13)
            self.assertLessEqual(r["best_exact_dual_lb"], r["best_nn_ub"])
            self.assertLessEqual(r["best_nn_ub"], r["selected_nn_ub"] + 1e-9)
            self.assertGreaterEqual(r["sro_fa_approx_lb_vs_best_nn"], 0.0)
            self.assertLessEqual(r["sro_fa_approx_lb_vs_best_nn"], r["sro_fa_approx_ub"] + 1e-9)

    def test_strict_unrepaired_matches_repaired(self):
        d = json.loads(S.read_text())
        for r in d["rows"]:
            self.assertLessEqual(abs(r["exact_dual_strict_v1_lb"] - r["best_exact_dual_lb"]), 1e-13)


if __name__ == "__main__":
    unittest.main()
