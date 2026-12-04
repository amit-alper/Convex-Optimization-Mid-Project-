"""Numerical and controlled-clock checks for the planar continuation."""

import sys
import unittest
from unittest.mock import patch

import numpy as np

from pipelines.paths import COURSE, SOLVERS

sys.path[:0] = [str(COURSE), str(SOLVERS)]
import problem
from core import budget as clock_budget
from core.budget import Budget
from core.derivatives import Model
from core.planar import FINAL_RESERVE_S
from core.weighted import WeightedModel
from optimizers import edge_trust_continuation as continuation
from optimizers import lbfgsb as optimizer


class EdgeTrustContinuationTests(unittest.TestCase):
    def setUp(self):
        # The first measurement favors either side of the middle anchor. The other two
        # favor the right side, but the left intersection is a strict local minimum.
        self.start = np.array([[.5, .5], [.625, .25], [.625, .75], [.4375, .5]])
        self.middle = self.start.copy()
        self.middle[-1, 0] = .49
        self.better = self.start.copy()
        self.better[-1, 0] = .625
        self.param = problem.Instance(
            dict(x0=self.start, edges=np.array([(0, 3), (3, 1), (2, 3)]),
                 dist=np.array([.125, 25 / 96, 25 / 96]), anchor=np.arange(3), anchor_pos=self.start[:3]),
            dict(kind="test", n=4, q=2, loss="huber", delta=.125),
        )
        self.model = Model(self.param)
        self.trust = np.array([.05, 1., 1.])
        self.now = 7.
        for module in (clock_budget, continuation, optimizer):
            self.enterContext(patch.object(module, "perf_counter", lambda: self.now))

    def escape_budget(self, seconds=1.5):
        return Budget(self.model, seconds, frac=1., incumbent=(self.start, self.param.objective(self.start)))

    def test_stage_values_and_gradients_match_the_edge_formula(self):
        # Use a Huber threshold with residuals on both sides of the quadratic cutoff.
        self.param.delta = .057
        self.model.delta = self.param.delta
        trust = np.array([.05, .4, .9])
        vector = self.model.to_vector(self.start)
        step = 1e-6
        for loss in ("huber", "squared"):
            self.param.loss = loss
            for fused in (False, True):
                with self.subTest(loss=loss, fused=fused):
                    samples = []

                    def minimize(evaluate, initial, **_):
                        samples.append(evaluate(initial))

                    def reference(v, alpha):
                        x = self.model.to_positions(v, self.start)
                        if alpha == 0.:
                            return self.param.objective(x)
                        r = self.param.residuals(x)
                        losses = problem.huber(r, self.param.delta) if loss == "huber" else .5 * r * r
                        return float(np.mean(trust ** alpha * losses))

                    budget, report = self.escape_budget(), {}
                    with (patch.object(continuation, "edge_trust", return_value=trust) as compute,
                          patch.object(optimizer, "minimize", minimize)):
                        continuation.edge_trust_continuation(budget, report, fused=fused)
                    compute.assert_called_once_with(self.param)
                    self.assertEqual([stage["alpha"] for stage in report["stages"]], [1., .5, 0.])
                    self.assertEqual(len(samples), 3)
                    for (value, gradient), alpha in zip(samples, (1., .5, 0.), strict=True):
                        self.assertEqual(value, reference(vector, alpha))
                        difference = [(reference(vector + dx, alpha) - reference(vector - dx, alpha)) / (2 * step)
                                      for dx in step * np.eye(vector.size)]
                        np.testing.assert_allclose(gradient, difference, rtol=1e-7, atol=1e-10)
                    self.assertEqual(budget.best_f, self.param.objective(self.start))
                    self.assertIsNone(report["stages"][-1]["surrogate_objective"])

    def test_scipy_crosses_a_basin_from_a_stationary_incumbent_at_fixed_work(self):
        np.testing.assert_allclose(self.model.gradient(self.start), 0., atol=1e-16)
        ordinary, treatment, report = self.escape_budget(), self.escape_budget(), {}
        scipy_minimize = optimizer.minimize

        def fixed_work(evaluate, initial, *, options, **kwargs):
            return scipy_minimize(evaluate, initial, options={**options, "maxiter": 40}, **kwargs)

        with (patch.object(continuation, "edge_trust", return_value=self.trust),
              patch.object(optimizer, "minimize", fixed_work)):
            optimizer.lbfgsb(self.model, self.start, ordinary)
            result = continuation.edge_trust_continuation(treatment, report)

        np.testing.assert_array_equal(ordinary.best_x, self.start)
        self.assertGreater(result[-1, 0], self.start[0, 0])
        self.assertEqual(self.param.violation(result), 0.)
        self.assertEqual(treatment.best_f, self.param.objective(result))
        self.assertLess(treatment.best_f, ordinary.best_f)
        self.assertEqual(report["status"], "improved")

    def test_absolute_cutoffs_warm_starts_and_retention_after_optimizer_error(self):
        budget, report = self.escape_budget(), {}
        calls = []
        points = iter((self.middle, self.better))
        before = self.param.objective(self.start)
        self.assertGreater(self.param.objective(self.middle), before)

        def compute(_param):
            self.now += .10
            return self.trust

        def polish(model, x, local, *, fused):
            calls.append((x.copy(), local.deadline, self.now, fused))
            if len(calls) == 3:
                raise RuntimeError("optimizer failed")
            point = next(points)
            local.offer(point)
            return point

        with (patch.object(continuation, "edge_trust", compute),
              patch.object(continuation, "lbfgsb", polish)):
            result = continuation.edge_trust_continuation(budget, report, fused=True)

        self.assertAlmostEqual(report["trust_s"], .10)
        expected = [self.start, self.middle, self.better]
        for (x, _, _, fused), positions in zip(calls, expected, strict=True):
            np.testing.assert_array_equal(x, positions)
            self.assertTrue(fused)
        np.testing.assert_allclose([cutoff for _, cutoff, _, _ in calls],
                                   budget.t0 + np.array([.225, .45, 1.5]) - FINAL_RESERVE_S)
        self.assertAlmostEqual(calls[0][2] - budget.t0, .10)
        self.assertEqual([stage["status"] for stage in report["stages"]], ["validated", "validated", "stage-error"])
        self.assertEqual([f for _, _, f in budget.log], [self.param.objective(x) for x in expected[1:]])
        self.assertNotEqual(report["stages"][0]["surrogate_objective"], budget.log[0][2])
        np.testing.assert_array_equal(result, self.better)
        self.assertEqual(budget.best_f, self.param.objective(self.better))

    def test_late_trust_uses_only_the_unexpired_stages(self):
        for delay, expected in ((.24, ["insufficient-time", "validated", "validated"]),
                                (.5, ["insufficient-time", "insufficient-time", "validated"]),
                                (1.5, ["insufficient-time"] * 3)):
            with self.subTest(delay=delay):
                budget, report = self.escape_budget(), {}

                def compute(_param):
                    self.now += delay
                    return self.trust

                def evaluate_start(evaluate, initial, **_):
                    evaluate(initial)

                with (patch.object(continuation, "edge_trust", compute),
                      patch.object(optimizer, "minimize", side_effect=evaluate_start) as minimize):
                    result = continuation.edge_trust_continuation(budget, report)
                self.assertEqual([stage["status"] for stage in report["stages"]], expected)
                self.assertEqual(minimize.call_count, expected.count("validated"))
                self.assertAlmostEqual(report["trust_s"], delay)
                np.testing.assert_array_equal(result, self.start)

    def test_expired_budget_starts_no_trust_or_validation(self):
        budget, report = self.escape_budget(0.), {}
        with (patch.object(continuation, "edge_trust") as compute,
              patch.object(optimizer, "minimize") as minimize,
              patch.object(self.param, "violation") as violation,
              patch.object(self.param, "objective") as objective):
            result = continuation.edge_trust_continuation(budget, report)
        compute.assert_not_called()
        minimize.assert_not_called()
        violation.assert_not_called()
        objective.assert_not_called()
        self.assertEqual(report["status"], "insufficient-time")
        np.testing.assert_array_equal(result, self.start)

    def test_invalid_trust_falls_back_to_the_official_stage(self):
        for weights in (np.array([.05, 0., 1.]), np.array([np.nan, 1., 1.]), np.ones(2)):
            with self.subTest(weights=weights):
                budget, report = self.escape_budget(), {}
                with (patch.object(continuation, "edge_trust", return_value=weights),
                      patch.object(optimizer, "minimize", side_effect=lambda evaluate, x, **_: evaluate(x)) as minimize):
                    continuation.edge_trust_continuation(budget, report)
                minimize.assert_called_once()
                self.assertEqual(report["trust_status"], "trust-error")
                self.assertEqual([stage["status"] for stage in report["stages"]], ["no-trust", "no-trust", "validated"])

    def test_late_weighted_score_is_excluded_from_the_warm_start(self):
        budget, report = self.escape_budget(), {}
        starts = []
        real_score = WeightedModel.loss_from_residuals

        def score(model, r):
            if len(starts) == 1:
                self.now = budget.t0 + .225 - FINAL_RESERVE_S
            return real_score(model, r)

        def minimize(evaluate, initial, **_):
            starts.append(initial.copy())
            evaluate(self.model.to_vector(self.better) if len(starts) == 1 else initial)

        with (patch.object(continuation, "edge_trust", return_value=self.trust),
              patch.object(WeightedModel, "loss_from_residuals", score),
              patch.object(optimizer, "minimize", minimize)):
            continuation.edge_trust_continuation(budget, report, fused=True)
        self.assertEqual(len(starts), 3)
        for vector in starts:
            np.testing.assert_array_equal(vector, self.model.to_vector(self.start))
        self.assertEqual(report["stages"][0]["status"], "no-candidate")
        np.testing.assert_array_equal(budget.best_x, self.start)

    def test_late_final_feasibility_or_score_keeps_earlier_validated_improvement(self):
        earlier = self.better.copy()
        earlier[-1, 0] = .60
        self.assertLess(self.param.objective(self.better), self.param.objective(earlier))
        for delayed in ("violation", "objective"):
            with self.subTest(delayed=delayed):
                budget, report = self.escape_budget(), {}
                calls = []
                real_function = getattr(self.param, delayed)
                official_checks = []
                score = self.param.objective

                def count_score(x):
                    official_checks.append(x.copy())
                    return score(x)

                def late(function, x):
                    if np.array_equal(x, self.better):
                        self.now = budget.deadline
                    return function(x)

                def publish(_model, _x, local, **_):
                    point = (earlier, earlier, self.better)[len(calls)]
                    calls.append(point)
                    local.offer_scored(point, 0., "test candidate")

                with (patch.object(continuation, "edge_trust", return_value=self.trust),
                      patch.object(continuation, "lbfgsb", publish),
                      patch.object(self.param, "objective", count_score),
                      patch.object(self.param, delayed, side_effect=lambda x: late(
                          count_score if delayed == "objective" else real_function, x))):
                    result = continuation.edge_trust_continuation(budget, report)
                self.assertEqual(report["stages"][-1]["status"], "validation-cutoff")
                self.assertEqual(len(official_checks), 2 if delayed == "violation" else 3)
                self.assertEqual(len(budget.log), 2)
                np.testing.assert_array_equal(result, earlier)

    def test_infeasible_stage_cannot_replace_a_feasible_incumbent(self):
        budget, report = self.escape_budget(), {}
        infeasible = self.better.copy()
        infeasible[0, 1] = .51

        def polish(_model, _x, local, **_):
            local.offer_scored(infeasible, 0., "test invalid anchor")

        with (patch.object(continuation, "edge_trust", return_value=self.trust),
              patch.object(continuation, "lbfgsb", polish),
              patch.object(self.param, "objective") as objective):
            continuation.edge_trust_continuation(budget, report)
        objective.assert_not_called()
        self.assertEqual([stage["status"] for stage in report["stages"]], ["infeasible"] * 3)
        self.assertEqual(budget.log, [])
        np.testing.assert_array_equal(budget.best_x, self.start)


if __name__ == "__main__":
    unittest.main()
