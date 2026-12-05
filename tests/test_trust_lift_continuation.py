"""Check derivatives, matched restarts, and planar incumbent protection."""

from collections import Counter
import sys
import unittest
from unittest.mock import patch

import numpy as np

from pipelines.paths import COURSE, SOLVERS

sys.path[:0] = [str(SOLVERS), str(COURSE)]
import problem
from core import budget as clock_budget
from experiments.trust_lift_continuation import benchmark, continuation as trial
from optimizers import dimension_lifting as height
from optimizers.height_recovery import PlanarModel


def model_for(positions, edges, distances, loss="huber"):
    param = problem.Instance(
        dict(x0=positions, edges=np.asarray(edges), dist=np.asarray(distances),
             anchor=np.array([0]), anchor_pos=positions[:1]),
        dict(kind="test", n=len(positions), q=2, loss=loss, delta=.1),
    )
    return PlanarModel(param)


def fixture():
    model = model_for(np.array([[0., 0.], [.5, 0.]]), [(0, 1)], [.3])
    point = model.param.x0
    seed = height.at_height(point, model.free, [.1])
    return model, trial.Start(point, model.objective(point), seed, model.objective(seed), (.04, .01))


class TrustedObjectiveTests(unittest.TestCase):
    def test_weighted_value_and_gradient_agree_with_reference_and_finite_differences(self):
        x = np.array([[.1, .1], [.4, .2], [.5, .6], [.75, .71]])
        edges = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)]
        weights = np.array([.3, .4, .65, .8, 1.])
        for loss in ("squared", "huber"):
            with self.subTest(loss=loss):
                model = model_for(x, edges, [.2, .1, .28, .65, .4], loss)
                lifted = height.at_height(x, model.free, [.04, -.02, .15])
                objective = trial.TrustedLiftedObjective(model, weights)
                vector = objective.vector(lifted)
                first, second = model.param.edges.T

                def reference(v):
                    positions = objective.positions(v)
                    r = np.linalg.norm(positions[first] - positions[second], axis=1) - model.param.dist
                    values = problem.huber(r, model.delta) if model.huber else .5 * r * r
                    return np.dot(values, weights) / len(r)

                value, gradient = objective.value_gradient(lifted)
                self.assertAlmostEqual(value, reference(vector), places=15)
                numerical = [(reference(vector + d) - reference(vector - d)) / 2e-6
                             for d in np.eye(vector.size) * 1e-6]
                np.testing.assert_allclose(gradient, numerical, rtol=1e-7, atol=1e-10)
                self.assertEqual(objective.positions(vector)[0, 2], 0.)
                plain_value, plain_gradient = height.LiftedObjective(model).value_gradient(lifted)
                same_value, same_gradient = trial.TrustedLiftedObjective(model, np.ones(len(edges))).value_gradient(lifted)
                self.assertEqual(plain_value, same_value)
                np.testing.assert_array_equal(plain_gradient, same_gradient)

    def test_coincident_edges_contribute_finite_value_and_zero_direction(self):
        x = np.array([[.2, .3], [.2, .3], [.2, .3]])
        for loss in ("squared", "huber"):
            model = model_for(x, [(0, 1), (0, 2)], [0., .2], loss)
            lifted = height.at_height(x, model.free, [0., 0.])
            objective = trial.TrustedLiftedObjective(model, [.3, .7])
            with np.errstate(all="raise"):
                value, gradient = objective.value_gradient(lifted)
            self.assertAlmostEqual(value, .7 * model.objective(lifted))
            np.testing.assert_array_equal(gradient, np.zeros(6))


class ContinuationTests(unittest.TestCase):
    def test_unweighted_checkpoint_matches_the_reviewed_optimizer_at_fixed_work(self):
        model, start = fixture()
        cap = 6
        original = trial.EvaluationCounter(trial.minimize, cap)
        expected, value, evaluations, stop = height.optimize_lifted(
            model, start.seed, start.seed_value, np.inf, minimizer=original.run,
        )
        compared = trial.EvaluationCounter(trial.minimize, cap)
        actual, score, count, reason = trial.optimize_checkpoint(
            height.LiftedObjective(model), start.seed, np.inf, compared,
        )
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual((score, count, reason, compared.calls), (value, evaluations, stop, original.calls))

    def test_both_arms_restart_with_the_course_score_and_same_full_bound(self):
        model, start = fixture()
        limits = trial.WorkCaps(10, 2, 2, 2)
        caps = (2, 8, 2, 2, 2)
        for trusted in (False, True):
            with self.subTest(trusted=trusted):
                calls = []

                def line_search(evaluate, initial, *, bounds, **_options):
                    phase = len(calls)
                    calls.append((initial.copy(), bounds, evaluate(initial)[0]))
                    candidate = initial.copy()
                    if phase == 0:
                        candidate[0] -= .05
                    for _ in range(caps[phase]):
                        evaluate(candidate)
                    self.fail("The hard cap must stop the final line-search call")

                with patch.object(trial, "edge_trust", return_value=np.array([.36])) as graph:
                    result, report, frames = trial.run_arm(model, start, trusted=trusted, caps=limits,
                                                           minimizer=line_search)
                self.assertEqual(graph.call_count, int(trusted))
                if trusted:
                    graph.assert_called_once_with(model.param)
                self.assertEqual(len(calls), 5)
                self.assertEqual(calls[0][2], start.seed_value * (.6 if trusted else 1.))
                self.assertEqual(report["checkpoint"]["weighted"], trusted)
                np.testing.assert_array_equal(calls[1][0], height.LiftedObjective(model).vector(frames["checkpoint"]))
                self.assertNotEqual(calls[0][0][0], calls[1][0][0])
                self.assertEqual(calls[1][2], model.objective(frames["checkpoint"]))
                self.assertEqual(calls[1][2], report["checkpoint"]["objective"])
                self.assertEqual([bounds.ub[-1] for _, bounds, _ in calls[:4]], [.25, .25, *start.bounds])
                stages = [report["checkpoint"], report["restored"], *report["recovery"]]
                self.assertEqual([stage["attempts"] for stage in stages], list(caps))
                self.assertEqual(model.param.violation(result), 0.)
                self.assertEqual(model.objective(result), report["retained_objective"])

    def test_late_weighted_evaluation_does_not_replace_the_checkpoint(self):
        model, start = fixture()
        objective = trial.TrustedLiftedObjective(model, [.5])
        value_gradient = objective.value_gradient
        now = 0.
        values = []

        def value_at(positions):
            nonlocal now
            value, gradient = value_gradient(positions)
            values.append(value)
            if len(values) == 2:
                now = 1.
            return value, gradient

        def line_search(evaluate, initial, **_options):
            evaluate(initial)
            candidate = initial.copy()
            candidate[0] -= .05
            evaluate(candidate)
            self.fail("The late evaluation must stop the phase")

        with (patch.object(trial, "perf_counter", lambda: now),
              patch.object(objective, "value_gradient", side_effect=value_at)):
            point, value, count, stop = trial.optimize_checkpoint(
                objective, start.seed, 1., trial.EvaluationCounter(line_search, None),
            )
        self.assertLess(values[1], values[0])
        self.assertEqual((value, count, stop), (values[0], 2, "lifting deadline"))
        np.testing.assert_array_equal(point, start.seed)

    def test_graph_scoring_that_crosses_checkpoint_skips_the_weighted_phase(self):
        model, start = fixture()
        now = 0.

        def score_graph(_param):
            nonlocal now
            now = 1.25
            return np.array([.36])

        def unweighted(m, seed, value, deadline, *, minimizer):
            self.assertIs(m, model)
            np.testing.assert_array_equal(seed, start.seed)
            self.assertEqual(value, start.seed_value)
            self.assertEqual(deadline, 5.)
            return seed, value, 0, "checked"

        report = {}
        with (
            patch.object(trial, "perf_counter", lambda: now),
            patch.object(height, "perf_counter", lambda: now),
            patch.object(trial, "edge_trust", side_effect=score_graph) as graph,
            patch.object(trial, "optimize_checkpoint") as prefix,
            patch.object(height, "optimize_lifted", side_effect=unweighted) as restored,
        ):
            trial.split_lift(model, start, 5., 5., report, {}, trusted=True, caps=None, minimizer=None)
        graph.assert_called_once_with(model.param)
        prefix.assert_not_called()
        restored.assert_called_once()
        self.assertEqual(report["checkpoint"]["stop"], "trust checkpoint cutoff")

    def test_late_unweighted_score_prevents_restart_from_weighted_point(self):
        model, start = fixture()
        now = 0.
        trial_point = start.seed.copy()
        trial_point[1, 0] -= .05

        def weighted(*_args):
            nonlocal now
            now = .3
            return trial_point, 0., 1, "checked"

        def score(_x):
            nonlocal now
            now = 4.3
            return .0

        report = {}
        with (
            patch.object(trial, "perf_counter", lambda: now),
            patch.object(height, "perf_counter", lambda: now),
            patch.object(trial, "edge_trust", return_value=np.array([.36])),
            patch.object(trial, "optimize_checkpoint", side_effect=weighted),
            patch.object(model, "objective", side_effect=score),
            patch.object(height, "optimize_lifted") as restored,
        ):
            lifted = trial.split_lift(model, start, 5., 5., report, {}, trusted=True, caps=None, minimizer=None)
        restored.assert_not_called()
        self.assertEqual(report["restored"]["objective"], start.seed_value)
        self.assertIsNone(report["checkpoint"]["objective"])
        np.testing.assert_array_equal(lifted, start.seed)

    def test_official_rescore_keeps_the_incumbent_when_recovery_is_worse(self):
        model, start = fixture()
        worse = np.array([[0., 0.], [.9, 0.]])

        def recover(_model, _lifted, _bounds, budget, *_args, **_options):
            budget.offer_scored(worse, 0., "simulated low auxiliary score")
            return []

        with (patch.object(trial, "split_lift", return_value=start.seed),
              patch.object(trial, "recover_with_bounds", side_effect=recover)):
            result, report, _ = trial.run_arm(model, start, trusted=True, caps=trial.WorkCaps(10, 2, 2, 2))
        self.assertEqual(report["status"], "kept-incumbent")
        self.assertEqual(report["retained_objective"], start.incumbent_value)
        np.testing.assert_array_equal(result, start.incumbent)

    def test_last_validation_after_deadline_keeps_the_incumbent(self):
        model, start = fixture()
        now = 0.
        original = model.param.objective
        improved = np.array([[0., 0.], [.3, 0.]])

        def recover(_model, _lifted, _bounds, budget, *_args, **_options):
            nonlocal now
            now = 8.
            budget.offer_scored(improved, original(improved), "valid before final check")
            return []

        def score(x):
            nonlocal now
            if now == 8.:
                now = 10.
            return original(x)

        with (
            patch.object(trial, "perf_counter", lambda: now),
            patch.object(trial.integrated, "perf_counter", lambda: now),
            patch.object(height, "perf_counter", lambda: now),
            patch.object(clock_budget, "perf_counter", lambda: now),
            patch.object(model.param, "objective", side_effect=score),
            patch.object(trial, "split_lift", return_value=start.seed),
            patch.object(trial, "recover_with_bounds", side_effect=recover),
        ):
            result, report, _ = trial.run_arm(model, start, trusted=True, window_s=10.)
        self.assertEqual(report["status"], "validation-cutoff")
        self.assertEqual(report["retained_objective"], start.incumbent_value)
        np.testing.assert_array_equal(result, start.incumbent)

    def test_equal_time_plan_balances_order_and_fixed_plan_has_six_calls(self):
        self.assertEqual(len(list(benchmark.trial_plan(timed=False))), 6)
        plan = list(benchmark.trial_plan(timed=True))
        self.assertEqual(len(plan), 12)
        self.assertEqual({row["escape_budget_s"] for row in plan}, {10.})
        self.assertEqual(set(Counter((r["instance"], r["arm"], r["order"]) for r in plan).values()), {1})


if __name__ == "__main__":
    unittest.main()
