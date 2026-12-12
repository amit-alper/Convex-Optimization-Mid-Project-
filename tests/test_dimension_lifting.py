"""Numerical derivative and retention checks for temporary dimension lifting."""

import sys
import unittest
from unittest.mock import patch

import numpy as np

from experiments.pipelines.paths import COURSE, SOLVERS

sys.path.insert(0, str(COURSE))
sys.path.insert(0, str(SOLVERS))
import problem
from core import budget as budget_module
from core.derivatives import Model
from experiments.lifting.dimension_lifting import benchmark
from optimizers import dimension_lifting as lift


def instance(x, edges, dist, loss):
    return problem.Instance(
        dict(x0=x, edges=np.array(edges), dist=np.array(dist), anchor=np.array([0]), anchor_pos=x[:1]),
        dict(kind="test", n=len(x), q=2, loss=loss, delta=0.1),
    )


class DimensionLiftingTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[.10, .23], [.33, .23], [.51, .29], [.71, .36], [.72, .65]])
        self.edges = [(0, 1), (1, 2), (2, 3), (3, 4), (1, 4), (0, 3), (0, 4)]
        self.dist = [.50, .08, .20, .11, .55, .50, .85]

    def test_grounded_height_curvature_matches_central_differences(self):
        v = np.array([0.4, -0.2, 0.3, 0.5])
        step = 1e-4
        for loss in ("squared", "huber"):
            with self.subTest(loss=loss):
                param = instance(self.x, self.edges, self.dist, loss)
                hessian = lift.grounded_height_hessian(Model(param), self.x)
                matrix = hessian.matrix
                self.assertEqual(matrix.shape, (4, 4))
                np.testing.assert_allclose(matrix.toarray(), matrix.toarray().T)
                f0 = problem.objective(self.x, param)
                f_plus = problem.objective(lift.at_height(self.x, param.free, step * v), param)
                f_minus = problem.objective(lift.at_height(self.x, param.free, -step * v), param)
                np.testing.assert_allclose((f_plus + f_minus - 2 * f0) / step**2, v @ matrix @ v,
                                           rtol=1e-5, atol=1e-9)
                modes, stop = lift.smallest_modes(hessian, np.inf)
                self.assertEqual(stop, "converged")
                expected = np.linalg.eigvalsh(matrix.toarray())[:3]
                np.testing.assert_allclose([m.rayleigh for m in modes], expected, atol=1e-13)
                lift.verify_modes(param, self.x, f0, hessian, modes, np.inf)
                self.assertTrue(modes[0].verified)
                self.assertLess(modes[0].finite_difference, 0)

    def test_3d_gradient_matches_course_score_directional_difference(self):
        step = 1e-6
        for loss in ("squared", "huber"):
            with self.subTest(loss=loss):
                param = instance(self.x, self.edges, self.dist, loss)
                model = lift.LiftedObjective(Model(param))
                lifted = lift.at_height(self.x, param.free, [.04, -.02, .06, -.03])
                vector = model.vector(lifted)
                direction = np.random.default_rng(1).standard_normal(vector.shape)
                plus = problem.objective(model.positions(vector + step * direction), param)
                minus = problem.objective(model.positions(vector - step * direction), param)
                value, gradient = model.value_gradient(lifted)
                self.assertAlmostEqual(value, problem.objective(lifted, param), delta=1e-15)
                np.testing.assert_allclose(gradient @ direction, (plus - minus) / (2 * step),
                                           rtol=1e-7, atol=1e-10)
                np.testing.assert_array_equal(model.positions(vector)[param.anchor, 2], 0)
                self.assertTrue(np.all((model.bounds.lb <= vector) & (vector <= model.bounds.ub)))

    def test_coincident_edges_distinguish_zero_target_curvature_from_cusps(self):
        x = np.array([[.2, .3], [.2, .3], [.7, .3]])
        for loss in ("squared", "huber"):
            with self.subTest(loss=loss):
                param = instance(x, [(0, 1), (1, 0), (0, 2)], [0.0, 0.2, 0.5], loss)
                model = Model(param)
                hessian = lift.grounded_height_hessian(model, x)
                self.assertEqual(hessian.coincident, 2)
                np.testing.assert_array_equal(hessian.cusp_edges, [[1, 0]])
                np.testing.assert_allclose(hessian.matrix.toarray(), [[1/3, 0], [0, 0]], atol=1e-15)
                lifted = lift.at_height(x, param.free, [0, 0])
                value, gradient = lift.LiftedObjective(model).value_gradient(lifted)
                self.assertTrue(np.isfinite(value) and np.isfinite(gradient).all())

    def test_lifted_only_gain_does_not_displace_the_planar_incumbent(self):
        param = instance(self.x, self.edges, self.dist, "squared")
        bad = lift.at_height(np.tile(self.x[0], (len(self.x), 1)), param.free, [.1, .1, .1, .1])
        with (
            patch.object(lift, "optimize_lifted", return_value=(bad, 0., 1, "simulated")),
            patch.object(benchmark, "lbfgsb"),
        ):
            x, report, _, _ = benchmark.run_trial(param, self.x, "lifting")
        self.assertEqual(report["lift_objective"], 0.)
        self.assertGreater(report["drop_objective"], report["start_objective"])
        np.testing.assert_array_equal(x, self.x)
        self.assertEqual(report["winner"], "incumbent")

    def test_curvature_probe_does_not_use_a_late_objective(self):
        param = instance(self.x, self.edges, self.dist, "squared")
        hessian = lift.grounded_height_hessian(Model(param), self.x)
        for duration, expected_calls in ((.03, 1), (.011, 2)):
            with self.subTest(late_evaluation=expected_calls):
                now = .98
                mode = lift.Mode(-.1, -.1, 0., np.array([1., 0., 0., 0.]))

                def evaluate(x):
                    nonlocal now
                    now += duration
                    return 1. - .05 * x[1, 2] ** 2

                with (
                    patch.object(lift, "perf_counter", lambda: now),
                    patch.object(param, "objective", side_effect=evaluate) as score,
                ):
                    lift.verify_modes(param, self.x, 1., hessian, [mode], 1.)
                self.assertEqual(score.call_count, expected_calls)
                self.assertIsNone(mode.finite_difference)
                self.assertFalse(mode.verified)

    def test_lifted_optimizer_does_not_score_a_trial_built_after_cutoff(self):
        param = instance(self.x, self.edges, self.dist, "squared")
        model = Model(param)
        seed = lift.at_height(self.x, param.free, np.zeros(len(param.free)))
        seed_score = problem.objective(seed, param)
        now = 0.
        original_positions = lift.LiftedObjective.positions

        def positions(lifted, vector):
            nonlocal now
            now = 1.01
            return original_positions(lifted, vector)

        def minimize(function, initial, **_):
            function(initial)
            self.fail("Expected the deadline to stop the evaluation")

        with (
            patch.object(lift, "perf_counter", lambda: now),
            patch.object(lift, "minimize", minimize),
            patch.object(lift.LiftedObjective, "positions", positions),
            patch.object(lift.LiftedObjective, "value_gradient", return_value=(seed_score, np.zeros(12))) as score,
        ):
            result, value, evaluations, _ = lift.optimize_lifted(model, seed, seed_score, 1.)
        score.assert_not_called()
        self.assertEqual(evaluations, 0)
        self.assertEqual(value, seed_score)
        np.testing.assert_array_equal(result, seed)

    def test_trial_records_time_spent_validating_the_retained_point(self):
        param = instance(self.x, self.edges, self.dist, "squared")
        now = 0.
        validating = False
        violation, objective = param.violation, param.objective

        def check_feasibility(x):
            nonlocal now, validating
            validating = True
            now += .10
            return violation(x)

        def score(x):
            nonlocal now
            if validating:
                now += .20
            return objective(x)

        with (
            patch.object(benchmark, "perf_counter", lambda: now),
            patch.object(budget_module, "perf_counter", lambda: now),
            patch.object(param, "violation", check_feasibility),
            patch.object(param, "objective", score),
            patch.object(benchmark, "lbfgsb"),
        ):
            _, summary, _, _ = benchmark.run_trial(param, self.x, "continued", limit=.25)
        self.assertAlmostEqual(summary["runtime_s"], .30)
        self.assertFalse(summary["on_time"])


if __name__ == "__main__":
    unittest.main()
