"""Deadline, feasibility, and recipe tests for the experimental final polisher."""

import sys
import unittest
from unittest.mock import patch

import numpy as np

from experiments.pipelines.paths import COURSE, SOLVERS

sys.path.insert(0, str(COURSE))
sys.path.insert(0, str(SOLVERS))
import final.lbfgsb_polish as gnc_v5_lbfgsb
import problem
from core import budget as budget_module
from core import pipeline as pipeline_module
from core.budget import Budget
from core.derivatives import Model
from initialization.baseline_initialization import mds_start
from optimizers import lbfgsb as optimizer


class LBFGSBTests(unittest.TestCase):
    def setUp(self):
        self.param = problem.load(COURSE / "public" / "A_1.npz")
        self.model = Model(self.param)

    def test_scipy_improves_the_feasible_start(self):
        start = problem.project(self.param.x0, self.param)
        budget = Budget(self.model, 2)
        result = optimizer.lbfgsb(self.model, start, budget)
        self.assertEqual(self.param.violation(result), 0)
        self.assertLess(self.model.objective(result), self.model.objective(start))
        np.testing.assert_array_equal(result, budget.best_x)

    def test_deadline_inside_line_search_retains_best_evaluated_point(self):
        model = self.model
        start = problem.project(self.param.x0, self.param)
        better = mds_start(self.param)
        now = 0.0

        def clock():
            return now

        def minimize(function, initial, *, method, jac, bounds, **_):
            nonlocal now
            self.assertEqual(method, "L-BFGS-B")
            self.assertTrue(jac)
            self.assertEqual(initial.shape, (model.n_vars,))
            np.testing.assert_array_equal(bounds.lb, [0.0])
            np.testing.assert_array_equal(bounds.ub, [1.0])
            initial_value, gradient = function(initial)
            self.assertEqual(gradient.shape, initial.shape)
            self.assertLess(function(model.to_vector(better))[0], initial_value)
            now = 0.049
            function(initial)
            self.fail("Expected the deadline check to exit the line search")

        with (
            patch.object(budget_module, "perf_counter", clock),
            patch.object(optimizer, "perf_counter", clock),
            patch.object(optimizer, "minimize", minimize),
        ):
            budget = Budget(model, 0.05, frac=1)
            result = optimizer.lbfgsb(model, start, budget)
        self.assertEqual(self.param.violation(result), 0)
        np.testing.assert_array_equal(result, better)
        np.testing.assert_array_equal(result, budget.best_x)

    def test_keeps_score_completed_before_cutoff_when_gradient_overruns(self):
        start = problem.project(self.param.x0, self.param)
        better = mds_start(self.param)
        real_gradient = self.model.gradient
        now = 0.0

        def clock():
            return now

        def gradient(x):
            nonlocal now
            now += 0.030 if np.array_equal(x, better) else 0.001
            return real_gradient(x)

        def minimize(function, initial, **_):
            nonlocal now
            function(initial)
            now = 0.030
            function(self.model.to_vector(better))
            self.fail("Expected the gradient overrun to stop the line search")

        with (
            patch.object(budget_module, "perf_counter", clock),
            patch.object(optimizer, "perf_counter", clock),
            patch.object(optimizer, "minimize", minimize),
            patch.object(self.model, "gradient", gradient),
        ):
            budget = Budget(self.model, 0.050, frac=1)
            result = optimizer.lbfgsb(self.model, start, budget)
        np.testing.assert_array_equal(result, better)
        np.testing.assert_array_equal(budget.best_x, better)
        self.assertAlmostEqual(budget.log[-1][0], 0.030)

    def test_pipeline_finalizes_near_cutoff_without_rescoring(self):
        start = problem.project(self.param.x0, self.param)
        better = mds_start(self.param)
        real_objective = self.model.objective
        now = 0.0

        def clock():
            return now

        def objective(x):
            nonlocal now
            now += 0.009
            return real_objective(x)

        def initialize(_model, _budget):
            return start

        def minimize(function, initial, **_):
            nonlocal now
            function(initial)
            function(self.model.to_vector(better))
            now = 0.040  # rescoring would run past the pipeline's 0.0425 s deadline

        with (
            patch.object(budget_module, "perf_counter", clock),
            patch.object(optimizer, "perf_counter", clock),
            patch.object(pipeline_module, "perf_counter", clock),
            patch.object(pipeline_module, "Model", return_value=self.model),
            patch.object(optimizer, "minimize", minimize),
            patch.object(gnc_v5_lbfgsb, "original_recipe",
                         side_effect=lambda _m, _t, *, final_polish: (initialize, [final_polish])),
            patch.object(self.model, "objective", side_effect=objective) as score,
        ):
            result, budget = gnc_v5_lbfgsb.run(self.param, 0.050)
        self.assertLess(now, budget.deadline)
        self.assertEqual(score.call_count, 3)
        self.assertEqual([tag for _, tag, _ in budget.log], ["init", "polish lbfgsb"])
        np.testing.assert_array_equal(result, better)

    def test_variant_reuses_original_steps_and_replaces_only_the_last(self):
        initialize, lm = object(), object()
        with patch.object(
            gnc_v5_lbfgsb, "original_recipe",
            side_effect=lambda _m, _t, *, final_polish: (initialize, [("polish lm", lm), final_polish]),
        ) as recipe:
            start, steps = gnc_v5_lbfgsb.recipe(self.model, 5)
        recipe.assert_called_once_with(self.model, 5, final_polish=("polish lbfgsb", optimizer.lbfgsb))
        self.assertIs(start, initialize)
        self.assertEqual(steps, [("polish lm", lm), ("polish lbfgsb", optimizer.lbfgsb)])


if __name__ == "__main__":
    unittest.main()
