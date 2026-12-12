"""Check the random-weight rubber-band starts of experiment 11."""

import sys
import unittest

import numpy as np

from experiments.pipelines.paths import COURSE, SOLVERS


sys.path.insert(0, str(COURSE))
sys.path.insert(0, str(SOLVERS))
import problem
from core.derivatives import Model
from final.gnc_pipeline import CONFIG
from initialization.noisy_harmonic import (
    jittered_harmonic, jittered_harmonic_start, lognormal_weights, noisy_harmonic, noisy_harmonic_start,
    uses_rubber_band, with_start,
)
from initialization.rubber_band import harmonic_start, spread_rubber_band_start


def load(name):
    return problem.load(COURSE / "public" / name)


class Weights(unittest.TestCase):
    def test_sigma_zero_gives_unit_weights(self):
        np.testing.assert_array_equal(lognormal_weights(50, 0.0, 3), np.ones(50))

    def test_weights_are_positive_with_mean_one(self):
        for sigma in (0.25, 0.5, 1.0):
            w = lognormal_weights(200_000, sigma, 0)
            self.assertTrue(np.all(w > 0))
            self.assertAlmostEqual(w.mean(), 1.0, delta=0.02)

    def test_seed_controls_the_draw(self):
        np.testing.assert_array_equal(lognormal_weights(100, 0.5, 7), lognormal_weights(100, 0.5, 7))
        self.assertFalse(np.array_equal(lognormal_weights(100, 0.5, 7), lognormal_weights(100, 0.5, 8)))


class Starts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.param = load("D_1.npz")
        cls.model = Model(cls.param)

    def test_sigma_zero_matches_the_reviewed_rubber_band(self):
        np.testing.assert_array_equal(noisy_harmonic(self.param, 0.0, 5), harmonic_start(self.param))

    def test_sigma_zero_start_matches_the_reviewed_start(self):
        reviewed = spread_rubber_band_start(self.param)
        np.testing.assert_array_equal(noisy_harmonic_start(self.model, None, sigma=0.0, seed=5), reviewed)

    def test_noise_changes_the_rubber_band_reproducibly(self):
        first = noisy_harmonic(self.param, 0.5, 1)
        np.testing.assert_array_equal(first, noisy_harmonic(self.param, 0.5, 1))
        self.assertFalse(np.array_equal(first, noisy_harmonic(self.param, 0.5, 2)))
        self.assertFalse(np.array_equal(first, harmonic_start(self.param)))

    def test_jitter_has_the_requested_rms_before_projection(self):
        base = harmonic_start(self.param)
        jittered = jittered_harmonic(self.param, 1e-4, 0)       # small enough to stay inside the box
        moved = jittered[self.param.free] - base[self.param.free]
        self.assertAlmostEqual(np.sqrt(np.mean(np.sum(moved * moved, axis=1))), 1e-4, places=9)

    def test_starts_are_feasible(self):
        for x in (noisy_harmonic_start(self.model, None, sigma=1.0, seed=0),
                  jittered_harmonic_start(self.model, None, scale=0.02, seed=0)):
            self.assertEqual(x.shape, (self.param.n, self.param.q))
            self.assertEqual(self.param.violation(x), 0.0)


class Wrapper(unittest.TestCase):
    def test_only_rubber_band_instances_are_replaced(self):
        def start(model, budget):
            return "replaced"

        def build(model, max_time):
            return "original", ["steps"]

        wrapped = with_start(start, CONFIG["spread_min"])(build)
        for name, expected in (("A_1.npz", "original"), ("B_1.npz", "original"),
                               ("C_1.npz", start), ("D_1.npz", start)):
            param = load(name)
            self.assertEqual(uses_rubber_band(param, CONFIG["spread_min"]), expected is start, name)
            initialize, steps = wrapped(Model(param), 20.0)
            self.assertIs(initialize, expected)
            self.assertEqual(steps, ["steps"])


if __name__ == "__main__":
    unittest.main()
