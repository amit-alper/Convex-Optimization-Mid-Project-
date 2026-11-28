"""Check the pieces of the gnc_v5 solver: model checks, weights, budget, pipeline, optimizers."""

import sys
import unittest
from time import perf_counter
from unittest.mock import Mock

import numpy as np

from pipelines.paths import COURSE, SOLVERS


sys.path.insert(0, str(COURSE))
sys.path.insert(0, str(SOLVERS))
import problem
from core import weights
from core.budget import Budget, QuietBudget
from core.derivatives import Model
from core.pipeline import solve
from optimizers.bb_pgd import bb_pgd, run_bb_pgd
from optimizers.gnc import gnc, run_gnc
from optimizers.weighted_lm import run_weighted_lm, weighted_lm


INSTANCES = sorted(path.name for path in (COURSE / "public").glob("*.npz"))


def load(name):
    return problem.load(COURSE / "public" / name)


class ModelChecks(unittest.TestCase):
    """The model checks of the standalone project, on the shared core.derivatives.Model."""

    def test_objective_matches_problem_on_all_public_instances(self):
        rng = np.random.default_rng(0)
        for name in INSTANCES:
            param = load(name)
            x = problem.project(param.x0 + 0.05 * rng.standard_normal(param.x0.shape), param)
            expected = problem.objective(x, param)
            self.assertLessEqual(abs(Model(param).objective(x) - expected), 1e-14 * max(1.0, expected), name)

    def test_gradient_and_jacobian_match_finite_differences(self):
        param = load("D_1.npz")
        model = Model(param)
        x = problem.project(param.x0, param)
        z = model.to_vector(x)
        v = np.random.default_rng(0).standard_normal(z.shape)
        h = 1e-6
        plus, minus = model.to_positions(z + h * v, x), model.to_positions(z - h * v, x)

        numeric = (model.objective(plus) - model.objective(minus)) / (2 * h)
        analytic = float(model.to_vector(model.gradient(x)) @ v)
        self.assertLessEqual(abs(numeric - analytic), 1e-5 * abs(analytic) + 1e-12)

        numeric_jv = (model.residuals(plus) - model.residuals(minus)) / (2 * h)
        self.assertLess(np.max(np.abs(numeric_jv - model.jacobian(x) @ v)), 1e-6)


class WeightTests(unittest.TestCase):
    def test_huber_rule_matches_model_and_slope(self):
        param = load("D_1.npz")
        model = Model(param)
        r = model.residuals(problem.project(param.x0, param))
        w = weights.w_for_loss(param.loss, param.delta)(r)
        np.testing.assert_allclose(w, model.huber_weights(r))
        np.testing.assert_allclose(w * r, model.loss_slope(r))

    def test_squared_and_geman_mcclure_limits(self):
        r = np.array([-3.0, 0.0, 0.5, 2.0])
        np.testing.assert_array_equal(weights.w_for_loss("squared", 0.1)(r), np.ones(4))
        np.testing.assert_allclose(weights.w_geman_mcclure(1e12, 1.0)(r), np.ones(4), rtol=1e-10)
        gm = weights.w_geman_mcclure(1.0, 1.0)(r)
        self.assertEqual(gm[1], 1.0)
        self.assertTrue(np.all(np.diff(gm[[1, 2, 3]]) < 0))     # weight falls with |r|


class BudgetTests(unittest.TestCase):
    def test_keeps_the_best_projected_point_and_skips_non_finite_offers(self):
        param = load("A_1.npz")
        budget = Budget(Model(param), 5)
        good = problem.project(np.full((param.n, param.q), 0.5), param)
        f_good = budget.offer(good + 3.0, "outside the box")       # projected before scoring
        self.assertEqual(f_good, problem.objective(problem.project(good + 3.0, param), param))
        f_x0 = budget.offer(param.x0, "x0")
        self.assertEqual(budget.offer(np.full_like(good, np.nan), "nan"), np.inf)
        best = min(f_good, f_x0)
        self.assertEqual(budget.best_f, best)
        self.assertEqual(problem.objective(budget.best_x, param), best)
        self.assertLessEqual(param.violation(budget.best_x), 0)

    def test_share_ends_earlier_and_forwards_offers(self):
        param = load("A_1.npz")
        budget = Budget(Model(param), 10)
        sub = budget.share(0.5)
        self.assertLess(sub.deadline, budget.deadline)
        sub.offer(param.x0, "sub")
        self.assertEqual(budget.best_tag, "sub")
        self.assertFalse(QuietBudget().expired())
        self.assertIsNone(QuietBudget(budget).offer(param.x0))
        self.assertEqual(budget.best_tag, "sub")

    def test_records_offers_on_a_geometric_schedule(self):
        param = load("A_1.npz")
        record = Mock()
        budget = Budget(Model(param), 5, record=record)
        for _ in range(12):
            budget.offer(param.x0)
        budget.record_final(budget.best_x)
        iterations = [call.kwargs["iteration"] for call in record.call_args_list]
        self.assertEqual(iterations, [0, 1, 2, 3, 4, 5, 7, 9, 12])


class PipelineTests(unittest.TestCase):
    def test_failing_initializer_and_step_fall_back_to_feasible_points(self):
        param = load("A_1.npz")

        def broken(model, x_or_budget, budget=None):
            raise RuntimeError("experimental step")

        def recipe(model, max_time):
            return broken, [("broken", broken), ("center", lambda m, x, b: np.full_like(x, 0.5))]

        x, budget = solve(param, 5, recipe)
        center = problem.project(np.full((param.n, param.q), 0.5), param)
        expected = min(problem.objective(problem.project(param.x0, param), param),
                       problem.objective(center, param))
        self.assertEqual(problem.objective(x, param), expected)
        self.assertEqual([tag for _, tag, _ in budget.log], ["init (fallback x0)", "center"])

    def test_broken_recipe_returns_projected_x0(self):
        param = load("A_1.npz")
        x, _ = solve(param, 5, lambda model, max_time: 1 / 0)
        np.testing.assert_array_equal(x, problem.project(param.x0, param))


class OptimizerTests(unittest.TestCase):
    def test_weighted_lm_decreases_the_weighted_cost_with_both_linear_solvers(self):
        param = load("D_1.npz")
        model = Model(param)
        x = problem.project(param.x0, param)
        rule = weights.w_for_loss(param.loss, param.delta)
        start = model.objective(x)
        for linear in ("direct", "cg"):
            budget = Budget(model, 60)
            y = weighted_lm(model, x, rule, budget, max_iters=5, linear=linear)
            self.assertLess(model.objective(y), start, linear)
            self.assertLessEqual(param.violation(y), 0)
            self.assertEqual(budget.best_f, model.objective(y))      # each accepted step is offered

    def test_gnc_ends_at_mu_one_and_returns_weights_in_unit_interval(self):
        param = load("D_1.npz")
        model = Model(param)
        budget = Budget(model, 4)
        x, w = gnc(model, problem.project(param.x0, param), budget, 2 * param.delta)
        self.assertEqual(w.shape, (len(param.dist),))
        self.assertTrue(np.all((w >= 0) & (w <= 1)))
        self.assertTrue(any("mu=1" in tag for _, tag, _ in budget.log))
        self.assertLessEqual(param.violation(x), 0)

    def test_bb_pgd_decreases_the_objective_monotonically(self):
        param = load("A_1.npz")
        model = Model(param)
        budget = Budget(model, 60)
        x = bb_pgd(model, param.x0, budget, max_iters=200, offer_every=1)
        values = [f for _, _, f in budget.log]
        self.assertTrue(np.all(np.diff(values) <= 0))
        self.assertLess(model.objective(x), model.objective(problem.project(param.x0, param)))

    def test_run_functions_follow_the_optimizer_convention(self):
        param = load("A_1.npz")
        original_x0 = param.x0.copy()
        start = problem.project(np.full((param.n, param.q), 0.5), param)
        for run in (run_weighted_lm, run_gnc, run_bb_pgd):
            record = Mock()
            started = perf_counter()
            x = run(param, 1.0, x0=start, record=record)
            self.assertLess(perf_counter() - started, 1.0, run.__name__)
            self.assertEqual(x.shape, (param.n, param.q))
            self.assertLessEqual(param.violation(x), 0)
            self.assertLess(problem.objective(x, param), problem.objective(start, param), run.__name__)
            self.assertGreaterEqual(record.call_count, 2)
            np.testing.assert_array_equal(param.x0, original_x0)


if __name__ == "__main__":
    unittest.main()
