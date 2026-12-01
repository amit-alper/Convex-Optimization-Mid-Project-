"""Numerical and deadline regressions for the opt-in planar evaluation."""

import sys
import unittest
from unittest.mock import patch

import numpy as np

from pipelines.paths import COURSE, SOLVERS

sys.path.insert(0, str(COURSE))
sys.path.insert(0, str(SOLVERS))
import problem
from core import budget as budget_module
from core.budget import Budget
from core.derivatives import Model
from initialization.baseline_initialization import mds_start
from optimizers import lbfgsb as optimizer
from optimizers.height_recovery import PlanarModel


class FusedEdgeTests(unittest.TestCase):
    def test_paired_scores_and_gradients_with_anchors_duplicates_and_zero_length(self):
        x = np.array([[.25, .25], [.50, .25], [.50, .25], [.75, .24], [.10, .70]])
        edges = np.array([(1, 0), (0, 1), (1, 2), (1, 1), (2, 3), (4, 1), (4, 3), (4, 0)])
        for loss in ("squared", "huber"):
            param = problem.Instance(
                dict(x0=x, edges=edges, dist=np.array([.4, .1, .2, 0., .4, .45, .2, .45]),
                     anchor=np.array([0, 4]), anchor_pos=x[[0, 4]]),
                dict(kind="test", n=len(x), q=2, loss=loss, delta=.15),
            )
            for model in (Model(param), PlanarModel(param)):
                with self.subTest(loss=loss, model=type(model).__name__):
                    def check(function, initial, **_):
                        value, gradient = function(initial)
                        self.assertEqual(value, model.objective(x))
                        np.testing.assert_array_equal(gradient, model.to_vector(model.gradient(x)))

                    with patch.object(optimizer, "minimize", check):
                        result = optimizer.lbfgsb(model, x, Budget(model, 2.), fused=True)
                    np.testing.assert_array_equal(result, x)

    def test_fused_line_search_computes_geometry_once(self):
        param = problem.load(COURSE / "public" / "C_1.npz")
        model = PlanarModel(param)
        x = problem.project(param.x0, param)

        def evaluate_once(function, initial, **_):
            function(initial)

        with (
            patch.object(optimizer, "minimize", evaluate_once),
            patch.object(model, "edge_geometry", wraps=model.edge_geometry) as geometry,
            patch.object(model, "objective", side_effect=AssertionError("duplicated objective geometry")),
            patch.object(model, "gradient", side_effect=AssertionError("duplicated gradient geometry")),
        ):
            budget = Budget(model, 2.)
            optimizer.lbfgsb(model, x, budget, fused=True)
        geometry.assert_called_once()
        self.assertEqual(budget.best_f, problem.objective(x, param))

    def test_fused_gradient_overrun_keeps_the_score_that_finished_in_time(self):
        param = problem.load(COURSE / "public" / "A_1.npz")
        model = Model(param)
        x = problem.project(param.x0, param)
        better = mds_start(param)
        gradient = model.gradient_from_edge_terms
        now = 0.

        def delayed_gradient(*args):
            nonlocal now
            now += .025 if now >= .030 else .001
            return gradient(*args)

        def evaluate(function, initial, **_):
            nonlocal now
            function(initial)
            now = .030
            function(model.to_vector(better))
            self.fail("The gradient overrun must stop the line search")

        with (
            patch.object(budget_module, "perf_counter", lambda: now),
            patch.object(optimizer, "perf_counter", lambda: now),
            patch.object(optimizer, "minimize", evaluate),
            patch.object(model, "gradient_from_edge_terms", delayed_gradient),
        ):
            budget = Budget(model, .050, frac=1.)
            result = optimizer.lbfgsb(model, x, budget, fused=True)
        np.testing.assert_array_equal(result, better)
        np.testing.assert_array_equal(budget.best_x, better)
        self.assertAlmostEqual(budget.log[-1][0], .030)

    def test_fused_score_completed_after_cutoff_is_discarded(self):
        param = problem.load(COURSE / "public" / "A_1.npz")
        model = PlanarModel(param)
        x = problem.project(param.x0, param)
        better = mds_start(param)
        loss = model.loss_from_residuals
        now = 0.

        def delayed_loss(r):
            nonlocal now
            if now >= .030:
                now = .051
            return loss(r)

        def evaluate(function, initial, **_):
            nonlocal now
            function(initial)
            now = .030
            function(model.to_vector(better))
            self.fail("The late score must stop the line search")

        with (
            patch.object(budget_module, "perf_counter", lambda: now),
            patch.object(optimizer, "perf_counter", lambda: now),
            patch.object(optimizer, "minimize", evaluate),
            patch.object(model, "loss_from_residuals", delayed_loss),
            patch.object(model, "gradient_from_edge_terms", wraps=model.gradient_from_edge_terms) as gradient,
        ):
            budget = Budget(model, .050, frac=1.)
            result = optimizer.lbfgsb(model, x, budget, fused=True)
        gradient.assert_called_once()
        np.testing.assert_array_equal(result, x)
        self.assertEqual(budget.best_f, problem.objective(x, param))


if __name__ == "__main__":
    unittest.main()
