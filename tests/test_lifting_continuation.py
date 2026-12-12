"""Checks for feasible rescaling, bounded recovery, and time reserved for zero height."""

import sys
import unittest
from time import perf_counter
from unittest.mock import patch

import numpy as np

from experiments.pipelines.paths import COURSE, SOLVERS

sys.path.insert(0, str(COURSE))
sys.path.insert(0, str(SOLVERS))
import problem
from core import budget as budget_module
from core.budget import Budget
from experiments.lifting.lifting_continuation import recovery as trial
from optimizers import dimension_lifting as lift, height_recovery as recovery
from optimizers.dimension_lifting import at_height, optimize_lifted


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
            patch.object(trial, "perf_counter", clock),
            patch.object(budget_module, "perf_counter", clock),
            patch.object(lift, "perf_counter", clock),
            patch.object(recovery, "optimize_lifted", optimize),
            patch.object(recovery, "lbfgsb", finish),
        ):
            result, summary, stages = trial.run_trial(param, self.x, self.lifted, "gradual", 2., model=model)
        np.testing.assert_allclose(limits, [[.06, .397], [.015, .794]])
        self.assertGreaterEqual(planar_windows[0], .60 * (2. - recovery.FINAL_RESERVE_S))
        self.assertEqual([row["stage"] for row in stages], ["h/2", "h/8", "zero"])
        self.assertEqual(stages[-1]["final_peak_height"], 0.)
        self.assertEqual(summary["winner"], "incumbent")
        np.testing.assert_array_equal(result, self.x)

    def test_zero_height_input_uses_only_the_planar_stage(self):
        lifted = at_height(self.x, self.param.free, [0., 0.])
        with patch.object(recovery, "optimize_lifted") as optimize:
            x, summary, stages = trial.run_trial(self.param, self.x, lifted, "gradual", 2.)
        optimize.assert_not_called()
        self.assertEqual([row["stage"] for row in stages], ["zero"])
        self.assertEqual(summary["gain_pct"], 0.)
        np.testing.assert_array_equal(x, self.x)

    def test_late_rescaled_seed_does_not_start_optimization_or_propagate(self):
        now = .9
        original = self.param.objective
        model = recovery.PlanarModel(self.param)

        def score(x):
            nonlocal now
            now = 1.01
            return original(x)

        with (
            patch.object(recovery, "perf_counter", lambda: now),
            patch.object(lift, "perf_counter", lambda: now),
            patch.object(self.param, "objective", score),
            patch.object(recovery, "optimize_lifted", side_effect=lambda _, x, f, *a, **k: (x, f, 0, "test")) as optimize,
        ):
            result, stage = recovery.positive_stage(model, self.lifted, .06, "h/2", 1.0)
        np.testing.assert_array_equal(result, self.lifted)
        self.assertIsNone(stage["seed_objective"])
        self.assertIsNone(stage["objective"])
        optimize.assert_not_called()

    def test_late_zero_seed_is_not_scored_as_a_planar_result(self):
        now = .9
        model = recovery.PlanarModel(self.param)
        original = model.objective
        budget = Budget(model, 2., frac=1, t0=0.)
        budget.offer_scored(self.x, original(self.x), "incumbent", evaluated_at=0.)

        def score(x):
            nonlocal now
            now = 1.01
            return original(x)

        with (
            patch.object(recovery, "perf_counter", lambda: now),
            patch.object(lift, "perf_counter", lambda: now),
            patch.object(model, "objective", score),
            patch.object(recovery, "lbfgsb") as optimize,
        ):
            stage = recovery.zero_stage(model, self.lifted, budget, 1.)
        self.assertIsNone(stage["seed_objective"])
        self.assertIsNone(stage["objective"])
        self.assertEqual(budget.best_tag, "incumbent")
        optimize.assert_not_called()

    def test_planar_recovery_does_not_promote_a_late_offer(self):
        now = .5
        model = recovery.PlanarModel(self.param)
        incumbent = self.x.copy()
        incumbent[1, 0] = .31
        lifted = self.lifted.copy()
        lifted[1, 0] = .4
        budget = Budget(model, 2., frac=1, t0=0.)
        budget.offer_scored(incumbent, model.objective(incumbent), "incumbent", evaluated_at=0.)

        def polish(_model, _x, local):
            nonlocal now
            now = 1.01
            local.offer_scored(self.x, model.objective(self.x), "late", evaluated_at=now)

        with (
            patch.object(recovery, "perf_counter", lambda: now),
            patch.object(lift, "perf_counter", lambda: now),
            patch.object(recovery, "lbfgsb", polish),
        ):
            stage = recovery.zero_stage(model, lifted, budget, 1.)
        self.assertEqual(stage["objective"], stage["seed_objective"])
        np.testing.assert_array_equal(budget.best_x, incumbent)

    def test_exhausted_recovery_returns_the_validated_planar_incumbent(self):
        incumbent = self.x.copy()
        incumbent[1, 0] = .31
        objective = problem.objective(incumbent, self.param)
        self.assertGreater(objective, 0.)
        # The lifted position drops to a better point, which requires a new score.
        model = recovery.PlanarModel(self.param)
        cases = ((0., 0., None), (0., 0., objective), (2., 2., objective), (2., 2.25, objective))
        for limit, preparation_s, cached in cases:
            with (
                self.subTest(limit=limit, preparation_s=preparation_s, cached=cached),
                patch.object(model, "objective", wraps=model.objective) as score,
                patch.object(recovery, "perf_counter", return_value=8.),
                patch.object(trial, "perf_counter", return_value=8.),
                patch.object(budget_module, "perf_counter", return_value=8.),
                patch.object(lift, "perf_counter", return_value=8.),
                patch.object(recovery, "optimize_lifted") as positive,
                patch.object(recovery, "lbfgsb") as planar,
            ):
                x, summary, stages = trial.run_trial(self.param, incumbent, self.lifted, "gradual", limit,
                                                     preparation_s=preparation_s, model=model, incumbent_score=cached)
                self.assertEqual(score.call_count, int(cached is None))
                np.testing.assert_array_equal(x, incumbent)
                self.assertFalse(np.shares_memory(x, incumbent))
                self.assertEqual(summary["winner"], "incumbent")
                self.assertEqual(summary["final_objective"], objective)
                self.assertEqual(summary["gain_pct"], 0.)
                self.assertEqual(summary["runtime_s"], preparation_s)
                self.assertEqual(summary["on_time"], preparation_s <= limit)
                self.assertIsNone(summary["lifted_objective"])
                self.assertEqual(stages[-1]["stop"], "zero-height initialization reached deadline")
                positive.assert_not_called()
                planar.assert_not_called()

    def test_final_validation_is_charged_to_the_trial_budget(self):
        now = 0.
        validating = False
        violation, objective = self.param.violation, self.param.objective

        def check_feasibility(x):
            nonlocal now, validating
            now += .10
            validating = True
            return violation(x)

        def score(x):
            nonlocal now
            if validating:
                now += .30
            return objective(x)

        with (
            patch.object(recovery, "perf_counter", lambda: now),
            patch.object(trial, "perf_counter", lambda: now),
            patch.object(lift, "perf_counter", lambda: now),
            patch.object(budget_module, "perf_counter", lambda: now),
            patch.object(self.param, "violation", check_feasibility),
            patch.object(self.param, "objective", score),
            patch.object(recovery, "lbfgsb"),
        ):
            _, summary, _ = trial.run_trial(self.param, self.x, self.lifted, "abrupt", 1., preparation_s=.7)
        self.assertAlmostEqual(summary["recovery_s"], .40)
        self.assertAlmostEqual(summary["runtime_s"], 1.10)
        self.assertFalse(summary["on_time"])


if __name__ == "__main__":
    unittest.main()
