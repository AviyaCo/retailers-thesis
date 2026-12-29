"""Focused unit tests for the 10-seed two-budget Retailer enrichment study (no heavy runs)."""
from fractions import Fraction
import unittest

import numpy as np

from exact_tree_dual import downward_float, repair_r3_dual, verify_exact_r3_dual
from study import paired_summary, random_points, random_seed, signed_rank_exact


class RetailerStudyTests(unittest.TestCase):
    def test_exact_dual_repair_handles_solver_noise_and_rounds_downward(self):
        pools = [
            [[5.0, 6.0, 7.0, 2.0, 1.5, 3.0], [4.8, 5.8, 6.8, 2.2, 1.7, 3.2]],
            [[5.0, 6.0, 7.0, 1.0, 2.5, 2.0]],
        ]
        raw_lam = [[0.3, 0.25], [0.51]]
        raw_a1 = [[[0.28, 0.29, 0.27], [0.22, 0.21, 0.23]], [[0.49, 0.48, 0.47]]]
        raw_a2 = [[[-1e-9, 0.0, 0.0], [0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0]]]
        raw_a3 = [[[0.05, 0.05, 0.05], [0.05, 0.05, 0.05]], [[0.05, 0.05, 0.05]]]
        cert = repair_r3_dual(pools, raw_lam, raw_a1, raw_a2, raw_a3)
        self.assertEqual(cert["exact_dual_violation"], 0)
        self.assertLessEqual(cert["repair_scale_gamma_float"], 1.0)
        self.assertEqual(cert["history_nodes"], 2)
        exact = Fraction(int(cert["exact_dual_numerator"]), int(cert["exact_dual_denominator"]))
        self.assertLessEqual(Fraction(cert["exact_dual_lower_f64"]), exact)
        third = Fraction(1, 3)
        self.assertLessEqual(Fraction(downward_float(third)), third)

    def test_verifier_rejects_infeasible_dual(self):
        pools = [[[5.0, 5.0, 5.0, 1.0, 1.0, 1.0]]]
        mu = {(5.0, 5.0, 5.0): Fraction(1, 2)}
        lam = [[Fraction(1)]]
        a1 = [[[Fraction(1), Fraction(1), Fraction(1)]]]
        a2 = [[[Fraction(0), Fraction(0), Fraction(0)]]]
        a3 = [[[Fraction(0), Fraction(0), Fraction(0)]]]
        with self.assertRaises(ValueError):
            verify_exact_r3_dual(pools, mu, lam, a1, a2, a3)

    def test_random_points_strict_box_membership_and_determinism(self):
        centers = np.array([[0.05, 6.0, 1.0, 0.1, 2.0, 3.0], [3.0, 4.0, 5.0, 6.0, 7.0, 8.0]])
        p1 = random_points(centers, 0.2, random_seed(9, 5))
        p2 = random_points(centers, 0.2, random_seed(9, 5))
        np.testing.assert_array_equal(p1, p2)
        lo = np.maximum(0.0, centers - 0.2)
        hi = centers + 0.2
        self.assertTrue((p1 >= lo).all() and (p1 <= hi).all())
        self.assertNotEqual(random_seed(0, 0), random_seed(0, 1))

    def test_paired_summary_and_exact_wilcoxon(self):
        diffs = [-0.5, -0.3, -0.2, -0.1, 0.0, -0.4, -0.25, -0.15, -0.35, -0.05]
        res = paired_summary(diffs)
        self.assertEqual(res["n"], 10)
        self.assertEqual((res["wins"], res["ties"], res["losses"]), (9, 1, 0))
        self.assertLess(res["t_p"], 0.005)
        self.assertLess(res["wilcoxon_p"], 0.005)
        self.assertAlmostEqual(signed_rank_exact([0.0, 0.0])[1], 1.0)


if __name__ == "__main__":
    unittest.main()
