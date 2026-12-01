"""Numerical derivative and retention checks for temporary dimension lifting."""

import sys
import unittest
from unittest.mock import patch

import numpy as np

from pipelines.paths import COURSE, SOLVERS

sys.path.insert(0, str(COURSE))
sys.path.insert(0, str(SOLVERS))
import problem
from core.derivatives import Model
from experiments.dimension_lifting import benchmark, lift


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
            patch.object(benchmark, "optimize_lifted", return_value=(bad, 0., 1, "simulated")),
            patch.object(benchmark, "lbfgsb"),
        ):
            x, report, _, _ = benchmark.run_trial(param, self.x, "lifting")
        self.assertEqual(report["lift_objective"], 0.)
        self.assertGreater(report["drop_objective"], report["start_objective"])
        np.testing.assert_array_equal(x, self.x)
        self.assertEqual(report["winner"], "incumbent")


if __name__ == "__main__":
    unittest.main()
