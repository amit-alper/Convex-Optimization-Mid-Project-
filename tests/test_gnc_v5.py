"""Check the pieces of the gnc_v5 solver: model checks, weights, budget, pipeline, optimizers, starts, the solver."""

import sys
import unittest
from time import perf_counter
from unittest.mock import Mock, patch

import numpy as np

from experiments.pipelines.paths import COURSE, SOLVERS


sys.path.insert(0, str(COURSE))
sys.path.insert(0, str(SOLVERS))
import problem
import final.gnc_pipeline as gnc_v5
from core import weights
from core.budget import Budget, QuietBudget
from core.derivatives import Model
from core.features import anchor_detour, anchor_spread
from core.pipeline import solve
from optimizers.bb_pgd import bb_pgd, run_bb_pgd
from optimizers.gnc import gnc, run_gnc
from optimizers.weighted_lm import run_weighted_lm, weighted_lm
from initialization.hop_mds import hop_mds_start
from initialization.rubber_band import SpreadModel, harmonic_start, spread_rubber_band_start, two_hop_pairs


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


class StartTests(unittest.TestCase):
    def test_features_separate_collinear_anchors_and_holes(self):
        self.assertLess(anchor_spread(load("B_1.npz")), 0.1)
        self.assertGreater(anchor_spread(load("C_1.npz")), 0.1)
        self.assertGreater(anchor_detour(load("C_1.npz")), 1.6)
        self.assertLess(anchor_detour(load("D_1.npz")), 1.6)

    def test_hop_mds_ignores_measured_values_and_beats_x0(self):
        param = load("B_1.npz")
        x = hop_mds_start(param)
        self.assertLessEqual(param.violation(x), 0)
        self.assertLess(problem.objective(x, param), problem.objective(problem.project(param.x0, param), param))
        scaled = load("B_1.npz")
        scaled.dist = scaled.dist * np.random.default_rng(0).uniform(0.5, 1.5, len(scaled.dist))
        scaled.dist *= np.median(param.dist) / np.median(scaled.dist)     # same median, other values
        np.testing.assert_allclose(hop_mds_start(scaled), x, atol=1e-12)

    def test_full_and_landmark_hop_mds_agree_roughly_on_a_small_instance(self):
        param = load("A_1.npz")
        full, landmarks = hop_mds_start(param, landmarks=None), hop_mds_start(param, landmarks=30)
        self.assertLess(np.median(np.linalg.norm(full - landmarks, axis=1)), 0.05)

    def test_rubber_band_puts_each_sensor_at_its_neighbors_average(self):
        param = load("D_1.npz")
        x = harmonic_start(param)
        first, second = param.edges.T
        total = np.zeros_like(x)
        np.add.at(total, first, x[second])
        np.add.at(total, second, x[first])
        degree = np.bincount(param.edges.ravel(), minlength=param.n)[:, None]
        inside = param.free[np.all((x[param.free] > 0) & (x[param.free] < 1), axis=1)]
        np.testing.assert_allclose(x[inside], (total / degree)[inside], atol=1e-8)

    def test_two_hop_pairs_are_unmeasured_and_capped(self):
        param = load("D_1.npz")
        first, second = two_hop_pairs(param, per_node=8, seed=0)
        measured = {tuple(sorted(edge)) for edge in param.edges.tolist()}
        self.assertFalse(measured & set(zip(first.tolist(), second.tolist())))
        self.assertTrue(np.all(first < second))
        self.assertLessEqual(np.bincount(first).max(), 8)

    def test_spread_model_damps_only_nearly_coincident_edges(self):
        param = load("D_1.npz")
        x = problem.project(param.x0, param)
        first, second = param.edges[0]
        free_end = first if first in set(param.free.tolist()) else second
        other = second if free_end == first else first
        x[free_end] = x[other] + 1e-15
        exact, damped = Model(param).jacobian(x), SpreadModel(param).jacobian(x)
        self.assertAlmostEqual(np.linalg.norm(exact[0].toarray()), 2 ** 0.5 if other in param.free else 1.0)
        self.assertLess(np.linalg.norm(damped[0].toarray()), 1e-2)
        np.testing.assert_array_equal(exact[1:].toarray(), damped[1:].toarray())

    def test_spread_improves_the_rubber_band_and_respects_a_deadline(self):
        param = load("D_1.npz")
        band = harmonic_start(param)
        x = spread_rubber_band_start(param)
        self.assertLess(problem.objective(x, param), problem.objective(band, param))
        expired = Mock(expired=Mock(return_value=True))
        np.testing.assert_array_equal(spread_rubber_band_start(param, expired), problem.project(param.x0, param))


class SolverTests(unittest.TestCase):
    def test_start_depends_on_loss_and_anchor_collinearity(self):
        chosen = {}
        for name, expected in (("A_1.npz", "mds_start"), ("B_1.npz", "hop_mds_start"),
                               ("C_1.npz", "spread_rubber_band_start"), ("D_1.npz", "spread_rubber_band_start")):
            param = load(name)
            with (patch.object(gnc_v5, "mds_start", return_value="mds_start"),
                  patch.object(gnc_v5, "hop_mds_start", return_value="hop_mds_start"),
                  patch.object(gnc_v5, "spread_rubber_band_start", return_value="spread_rubber_band_start")):
                chosen[name] = gnc_v5.choose_start(Model(param), Budget(Model(param), 5))
            self.assertEqual(chosen[name], expected, name)

    def test_huber_recipe_runs_every_step_and_beats_its_start_within_budget(self):
        param = load("D_1.npz")
        started = perf_counter()
        x, budget = gnc_v5.run(param, 3.0)
        self.assertLess(perf_counter() - started, 3.0)
        self.assertLessEqual(param.violation(x), 0)
        steps = {tag.split(" mu=")[0] for _, tag, _ in budget.log}
        self.assertTrue({"init", "warmup", "gnc", "polish lm", "polish pgd"} <= steps, steps)
        self.assertLess(problem.objective(x, param), budget.log[0][2])
        self.assertEqual(problem.objective(x, param), budget.best_f)

    def test_squared_instance_solves_to_the_mds_pgd_minimum_and_records_a_trace(self):
        param = load("A_1.npz")
        record = Mock()
        x = gnc_v5.solve(param, 1.0, record=record)
        self.assertLess(problem.objective(x, param), 1e-6)
        iterations = [call.kwargs["iteration"] for call in record.call_args_list]
        self.assertGreaterEqual(len(iterations), 3)
        self.assertTrue(np.all(np.diff(iterations) > 0))
        np.testing.assert_array_equal(record.call_args_list[-1].args[0], x)
        np.testing.assert_array_equal(gnc_v5.solver(param, 1.0), x)


if __name__ == "__main__":
    unittest.main()
