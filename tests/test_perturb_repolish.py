"""Check the perturb-and-repolish branch of experiment 06."""

import sys
import unittest

import numpy as np

from pipelines.paths import COURSE, SOLVERS


sys.path.insert(0, str(COURSE))
sys.path.insert(0, str(SOLVERS))
import problem
from core.budget import Budget
from core.derivatives import Model
from initialization.rubber_band import spread_rubber_band_start
from optimizers.perturb_repolish import (lognormal, perturb_jitter, perturb_modes, perturb_weights, repolish,
                                         soft_modes)


def rms(a, b, free):
    return float(np.sqrt(np.mean(np.sum((a[free] - b[free]) ** 2, axis=1))))


class Perturbations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.param = problem.load(COURSE / "public" / "D_1.npz")
        cls.model = Model(cls.param)
        cls.x = spread_rubber_band_start(cls.param)

    def test_lognormal_factors_are_positive_with_mean_one(self):
        f = lognormal(200_000, 1.0, 0)
        self.assertTrue(np.all(f > 0))
        self.assertAlmostEqual(f.mean(), 1.0, delta=0.02)

    def test_jitter_and_modes_have_the_requested_rms(self):
        amplitude = 1e-4
        inside = problem.project(0.5 + 0.9 * (self.x - 0.5), self.param)   # no sensor on the box edge
        moved = perturb_jitter(self.model, inside, amplitude=amplitude, seed=0)
        self.assertAlmostEqual(rms(moved, inside, self.param.free), amplitude, places=9)
        modes = soft_modes(self.model, inside, 6)
        self.assertEqual(modes.shape, (len(self.param.free), 6))
        moved = perturb_modes(self.model, inside, modes, amplitude=amplitude, seed=0)
        self.assertAlmostEqual(rms(moved, inside, self.param.free), amplitude, places=9)

    def test_soft_modes_are_smooth_on_the_graph(self):
        # The softest modes change little across measured edges compared with white noise.
        modes = soft_modes(self.model, self.x, 4)
        column = np.full(self.param.n, np.nan)
        column[self.param.free] = modes[:, 0]
        first, second = self.param.edges.T
        free_edges = ~np.isnan(column[first]) & ~np.isnan(column[second])
        smooth = np.mean((column[first] - column[second])[free_edges] ** 2)
        noise = np.random.default_rng(0).standard_normal(len(self.param.free))
        noise /= np.linalg.norm(noise)
        column[self.param.free] = noise
        rough = np.mean((column[first] - column[second])[free_edges] ** 2)
        self.assertLess(smooth, 0.01 * rough)

    def test_weight_perturbation_moves_the_layout_reproducibly_and_offers_nothing(self):
        budget = Budget(self.model, 60.0)
        first = perturb_weights(self.model, self.x, budget, sigma=1.0, seed=3, iters=3)
        self.assertIsNone(budget.best_x)
        np.testing.assert_array_equal(first, perturb_weights(self.model, self.x, budget, sigma=1.0, seed=3,
                                                             iters=3))
        self.assertGreater(rms(first, self.x, self.param.free), 0)
        self.assertEqual(self.param.violation(first), 0.0)

    def test_repolish_improves_and_offers_a_feasible_point(self):
        budget = Budget(self.model, 60.0)
        start_value = self.param.objective(self.x)
        result = repolish(self.model, self.x, budget)
        self.assertEqual(self.param.violation(result), 0.0)
        self.assertLess(budget.best_f, start_value)
        self.assertLessEqual(self.param.objective(result), start_value)


if __name__ == "__main__":
    unittest.main()
