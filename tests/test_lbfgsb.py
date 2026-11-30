"""Deadline, feasibility, and recipe tests for the experimental final polisher."""

import sys
import unittest
from unittest.mock import patch

import numpy as np

from pipelines.paths import COURSE, SOLVERS

sys.path.insert(0, str(COURSE))
sys.path.insert(0, str(SOLVERS))
import gnc_v5_lbfgsb
import problem
from core import budget as budget_module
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

    def test_variant_reuses_original_steps_and_replaces_only_the_last(self):
        initialize, lm, pgd = object(), object(), object()
        with patch.object(
            gnc_v5_lbfgsb, "original_recipe", return_value=(initialize, [("polish lm", lm), ("polish pgd", pgd)])
        ):
            start, steps = gnc_v5_lbfgsb.recipe(self.model, 5)
        self.assertIs(start, initialize)
        self.assertEqual(steps, [("polish lm", lm), ("polish lbfgsb", optimizer.lbfgsb)])


if __name__ == "__main__":
    unittest.main()
