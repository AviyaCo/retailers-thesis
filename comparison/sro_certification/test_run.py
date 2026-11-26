"""Focused mathematical regressions for the training-only certificate pilot."""
import tempfile
from pathlib import Path
import unittest

import numpy as np
import run


class Certificates(unittest.TestCase):
    def test_cross_box_history_is_not_an_information_signal(self):
        paths = [[[0., 0., 0., 10., 0., 0.]],
                 [[0., 0., 0., 0., 10., 0.]]]
        with tempfile.TemporaryDirectory() as d:
            result = run.tree_bound(paths, Path(d)/"tree", 30.)
            pi = [run.tree_bound([p], Path(d)/f"pi{i}", 30.)["lower"]
                  for i, p in enumerate(paths)]
        # Revealing the box index would permit a warehouse of ten units,
        # shipped to the correct retailer, with cost 3 rather than the
        # optimal common policy's cost 5 (zero inventories, shortage only).
        self.assertAlmostEqual(result["lower"], 5., places=6)
        self.assertAlmostEqual(np.mean(pi), 2.5, places=6)
        self.assertEqual(result["history_nodes"], 1)

    def test_radius_zero_and_no_witness_clipping(self):
        centers = np.array([[1., 2., 3., 4., 5., 6.]])
        pools = run.corner_pool(centers, 0.)
        self.assertEqual(pools, [centers.tolist()])
        run.membership(pools, centers, 0.)
        invalid = np.array(pools)
        invalid[0, 0, 0] += 1e-5
        with self.assertRaises(ValueError):
            run.membership(invalid, centers, 0.)

    def test_error_bounds_do_not_mix_policy_classes(self):
        policies = [dict(id="a", policy_class="original", lower=13., upper=14.),
                    dict(id="b", policy_class="original", lower=11., upper=12.),
                    dict(id="c", policy_class="different", lower=10., upper=10.5)]
        result = {r["policy"]: r for r in run.bound_errors(10., policies)}
        self.assertEqual(result["a"]["optimization_lower"], 1.)
        self.assertEqual(result["a"]["optimization_upper"], 4.)
        self.assertEqual(result["a"]["approximation_upper"], 2.)
        self.assertEqual(result["c"]["approximation_upper"], .5)
        with self.assertRaises(ValueError):
            run.bound_errors(13., policies)


if __name__ == "__main__":
    unittest.main()
