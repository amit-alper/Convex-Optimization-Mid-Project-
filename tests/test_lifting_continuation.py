"""Checks for feasible rescaling, bounded recovery, and time reserved for zero height."""

import sys
import unittest
from time import perf_counter
from unittest.mock import patch

import numpy as np

from pipelines.paths import COURSE, SOLVERS

sys.path.insert(0, str(COURSE))
sys.path.insert(0, str(SOLVERS))
import problem
from core import budget as budget_module
from experiments.dimension_lifting.lift import at_height, optimize_lifted
from experiments.lifting_continuation import recovery


class LiftingContinuationTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[0., 0.], [.3, 0.], [0., .4]])
        self.param = problem.Instance(
            dict(x0=self.x, edges=np.array([(0, 1), (0, 2), (1, 2)]), dist=np.array([.3, .4, .5]),
                 anchor=np.array([0]), anchor_pos=self.x[:1]),
            dict(kind="test", n=3, q=2, loss="huber", delta=.1),
        )
        self.lifted = at_height(self.x, self.param.free, [.12, -.06])

    def test_rescaling_preserves_xy_anchors_and_height_ratios(self):
        cap = recovery.peak_height(self.lifted) / 8
        scaled = recovery.rescale_heights(self.lifted, cap)
        np.testing.assert_array_equal(scaled[:, :2], self.x)
        np.testing.assert_allclose(scaled[:, 2], self.lifted[:, 2] / 8)
        self.assertEqual(recovery.peak_height(scaled), cap)
        self.assertEqual(scaled[0, 2], 0)
        self.assertEqual(recovery.peak_height(self.lifted), .12)

    def test_scipy_uses_tightened_height_bounds_and_the_course_loss(self):
        param = self.param
        cap = .02
        seed = recovery.rescale_heights(self.lifted, cap)
        seed_score = problem.objective(seed, param)
        result, score, evaluations, _ = optimize_lifted(
            recovery.PlanarModel(param), seed, seed_score, perf_counter() + 1., height_limit=cap,
        )
        self.assertGreater(evaluations, 0)
        self.assertLessEqual(score, seed_score)
        self.assertAlmostEqual(score, problem.objective(result, param), delta=1e-15)
        self.assertLessEqual(recovery.peak_height(result), cap)
        self.assertEqual(param.violation(result[:, :2]), 0)
        self.assertEqual(result[0, 2], 0)

    def test_caps_use_original_height_and_leave_time_for_planar_polishing(self):
        param = self.param
        model = recovery.PlanarModel(param)
        now = 0.0
        limits = []
        planar_windows = []

        def clock():
            return now

        def optimize(_model, x, _score, deadline, *, height_limit):
            nonlocal now
            limits.append((height_limit, deadline))
            self.assertLessEqual(recovery.peak_height(x), height_limit)
            now = deadline - .006
            result = x.copy()
            result[:, 2] *= .2
            return result, problem.objective(result, param), 1, "test"

        def finish(_model, x, budget):
            planar_windows.append(budget.remaining())
            self.assertEqual(x.shape, self.x.shape)
            self.assertEqual(param.violation(x), 0)

        with (
            patch.object(recovery, "perf_counter", clock),
            patch.object(budget_module, "perf_counter", clock),
            patch.object(recovery, "optimize_lifted", optimize),
            patch.object(recovery, "lbfgsb", finish),
        ):
            result, summary, stages = recovery.run_trial(param, self.x, self.lifted, "gradual", 2., model=model)
        np.testing.assert_allclose(limits, [[.06, .397], [.015, .794]])
        self.assertGreaterEqual(planar_windows[0], .60 * (2. - recovery.FINAL_RESERVE_S))
        self.assertEqual([row["stage"] for row in stages], ["h/2", "h/8", "zero"])
        self.assertEqual(stages[-1]["final_peak_height"], 0.)
        self.assertEqual(summary["winner"], "incumbent")
        np.testing.assert_array_equal(result, self.x)

    def test_zero_height_input_uses_only_the_planar_stage(self):
        lifted = at_height(self.x, self.param.free, [0., 0.])
        with patch.object(recovery, "optimize_lifted") as optimize:
            x, summary, stages = recovery.run_trial(self.param, self.x, lifted, "gradual", 2.)
        optimize.assert_not_called()
        self.assertEqual([row["stage"] for row in stages], ["zero"])
        self.assertEqual(summary["gain_pct"], 0.)
        np.testing.assert_array_equal(x, self.x)


if __name__ == "__main__":
    unittest.main()
