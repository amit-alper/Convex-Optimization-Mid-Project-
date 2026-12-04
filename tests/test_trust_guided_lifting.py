"""Numerical, deadline, and protocol checks for trust-guided height proposals."""

import sys
import unittest
from unittest.mock import patch

import numpy as np

from pipelines.paths import COURSE, SOLVERS

sys.path[:0] = [str(COURSE), str(SOLVERS)]
import problem
from core import budget as clock_budget
from core.derivatives import Model
from experiments.trust_guided_lifting import benchmark as matched
from optimizers import dimension_lifting as height, trust_guided_lifting as guided


def instance(x, edges, dist, anchors, *, loss="huber", delta=.2):
    anchors = np.array(anchors)
    return problem.Instance(
        dict(x0=x, edges=np.array(edges), dist=np.array(dist), anchor=anchors, anchor_pos=x[anchors]),
        dict(kind="test", n=len(x), q=2, loss=loss, delta=delta),
    )


class TrustGuidedLiftingTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[0., .5], [.25, .5], [.5, .5]])
        self.param = instance(self.x, [(0, 1), (2, 0)], [.35, .65], [0])
        self.model = Model(self.param)
        self.score = self.param.objective(self.x)
        self.now = 4.
        for module in (height, guided, matched, clock_budget, matched.lifting):
            self.enterContext(patch.object(module, "perf_counter", lambda: self.now))

    def test_weighted_height_hessian_matches_formula_and_finite_differences(self):
        x = np.array([[.1, .1], [.1, .1], [.1, .1], [.6, .6], [.8, .3]])
        weights = np.array([.1, .4, 1., .7])
        vector = np.array([.3, .3, -.2])
        for loss in ("huber", "squared"):
            with self.subTest(loss=loss):
                param = instance(x, [(0, 1), (1, 2), (3, 4), (2, 3)], [0., .2, .41, .6], [0, 4], loss=loss)
                model = Model(param)
                weighted = height.grounded_height_hessian(model, x, edge_weights=weights)
                original = height.grounded_height_hessian(model, x)
                ones = height.grounded_height_hessian(model, x, edge_weights=np.ones(4))
                np.testing.assert_array_equal(ones.matrix.toarray(), original.matrix.toarray())
                self.assertEqual(weighted.coincident, 2)
                np.testing.assert_array_equal(weighted.cusp_edges, [[1, 2]])

                distance = np.linalg.norm(x[param.edges[:, 0]] - x[param.edges[:, 1]], axis=1)
                r = distance - param.dist
                slope = np.clip(r, -param.delta, param.delta) if loss == "huber" else r
                coefficients = np.array([1., 0., slope[2] / distance[2], slope[3] / distance[3]])
                incidence = np.array([[-1., 0., 0.], [1., -1., 0.], [0., 0., 1.], [0., 1., -1.]])
                expected = incidence.T @ np.diag(weights * coefficients) @ incidence / len(weights)
                np.testing.assert_allclose(weighted.matrix.toarray(), expected, atol=1e-15)

                def value(step):
                    residuals = param.residuals(height.at_height(x, param.free, step * vector))
                    losses = problem.huber(residuals, param.delta) if loss == "huber" else .5 * residuals**2
                    return np.mean(weights * losses)

                step = 1e-4
                estimate = (value(step) + value(-step) - 2 * value(0.)) / step**2
                np.testing.assert_allclose(estimate, vector @ weighted.matrix @ vector, rtol=1e-5, atol=1e-9)

    def test_rejects_invalid_curvature_weights(self):
        for weights in ([1.], [0., 1.], [-.5, 1.], [np.nan, 1.], [np.inf, 1.]):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                height.grounded_height_hessian(self.model, self.x, edge_weights=weights)

    def test_weighted_negative_mode_must_have_negative_original_curvature(self):
        x = np.array([[0., .5], [1., .5], [.5, .5]])
        param = instance(x, [(0, 2), (1, 2)], [.4, .55], [0, 1])
        model = Model(param)
        original = height.grounded_height_hessian(model, x)
        score = param.objective(x)
        with patch.object(guided, "edge_trust", return_value=np.array([.1, 1.])) as compute:
            modes = guided.trust_modes(model, x, score, original, np.inf, {})
        compute.assert_called_once_with(param)
        self.assertEqual(len(modes), 1)
        mode = modes[0]
        self.assertLess(mode.eigenvalue, 0.)
        self.assertAlmostEqual(mode.rayleigh, .05)
        self.assertGreater(mode.finite_difference, 0.)
        self.assertFalse(mode.verified)
        _, score_lifted = guided.score_seed_at_peak(param, x, mode, height.seed_peak(param), np.inf)
        self.assertGreater(score_lifted, score)

    def test_selected_trust_seed_uses_the_original_lifted_objective(self):
        report, calls = {}, []
        direction = height.Mode(-.2, -.1, 0., np.array([1., 1.]), verified=True)

        def optimize(model, seed, value, deadline):
            calls.append((model, seed, value, deadline))
            return seed, value, 1, "fixed test"

        with patch.object(guided, "trust_modes", return_value=[direction]):
            modes, result = guided.prepare_trust_guided_lift(self.model, self.x, self.score, 5., report,
                                                           optimize=optimize)
        self.assertEqual(report["seed_source"], "trust")
        [(model, seed, score, deadline)] = calls
        self.assertIs(model, self.model)
        self.assertAlmostEqual(deadline, 4.65)
        np.testing.assert_array_equal(seed[:, :2], self.x)
        np.testing.assert_array_equal(seed[self.param.anchor, 2], 0.)
        np.testing.assert_array_equal(seed[self.param.free, 2], height.seed_peak(self.param))
        np.testing.assert_array_equal(seed, result)
        self.assertEqual(score, self.param.objective(seed))
        self.assertAlmostEqual(height.LiftedObjective(model).value_gradient(seed)[0], score, delta=1e-15)
        for mode in modes:
            _, original_score = guided.score_seed_at_peak(self.param, self.x, mode, height.seed_peak(self.param), 5.)
            self.assertLess(score, original_score)

    def test_uphill_or_tied_seed_keeps_the_reviewed_original_seed(self):
        param = instance(self.x, [(0, 1), (2, 0)], [.35, .50001], [0])
        model, score = Model(param), param.objective(self.x)
        modes, _ = height.smallest_modes(height.grounded_height_hessian(model, self.x), np.inf)
        for trust in modes:
            with self.subTest(mode=trust.vector):
                trust.verified = True
                _, value = guided.score_seed_at_peak(param, self.x, trust, height.seed_peak(param), np.inf)
                if trust is modes[1]:
                    self.assertGreater(value, score)
                report = {}

                def optimize(_model, seed, objective, _deadline):
                    return seed, objective, 0, "fixed test"

                with patch.object(guided, "trust_modes", return_value=[trust]):
                    _, result = guided.prepare_trust_guided_lift(model, self.x, score, 5., report,
                                                               optimize=optimize)
                original, _ = height.seed_height(param, self.x, modes[0], score, np.inf)
                np.testing.assert_array_equal(result, original)
                self.assertEqual(report["seed_source"], "original")
                self.assertEqual(report["trust_seed_stop"], "no better finite seed")

    def test_late_trust_computation_preserves_fallback_on_the_remaining_clock(self):
        report, deadlines = {}, []

        def compute(_param):
            self.now = 4.13
            return np.ones(2)

        def optimize(_model, seed, value, deadline):
            deadlines.append(deadline)
            return seed, value, 1, "fixed test"

        with (patch.object(guided, "edge_trust", side_effect=compute),
              patch.object(guided, "grounded_height_hessian") as build):
            _, result = guided.prepare_trust_guided_lift(self.model, self.x, self.score, 5.5, report,
                                                       curvature_cap_s=.1, lift_share=.45, optimize=optimize)
        build.assert_not_called()
        self.assertEqual(report["trust_stop"], "curvature deadline")
        self.assertEqual(report["seed_source"], "original")
        self.assertAlmostEqual(report["trust_s"], .13)
        self.assertLess(self.param.objective(result), self.score)
        np.testing.assert_allclose(deadlines, [4.13 + .45 * (5.5 - 4.13)])

    def test_late_finite_trust_probe_never_reaches_3d_optimization(self):
        score = self.param.objective
        mode = height.Mode(-.2, -.1, 0., np.array([1., 1.]), verified=True)
        for finished in (4.1, 5.):
            with self.subTest(finished=finished):
                self.now = 4.
                report = {}

                def evaluate(x):
                    if np.count_nonzero(x[self.param.free, 2]) == 2:
                        self.now = finished
                    return score(x)

                def optimize(_model, seed, value, _deadline):
                    return seed, value, 1, "fixed test"

                with (patch.object(guided, "trust_modes", return_value=[mode]),
                      patch.object(self.param, "objective", evaluate),
                      patch.object(height, "optimize_lifted", side_effect=optimize) as lift):
                    _, positions = guided.prepare_trust_guided_lift(self.model, self.x, self.score, 5., report,
                                                                  curvature_cap_s=.1)
                self.assertEqual(report["trust_seed_stop"], "curvature deadline")
                if finished == 5.:
                    lift.assert_not_called()
                    self.assertIsNone(positions)
                    self.assertEqual(report["lift_stop"], "work deadline")
                else:
                    lift.assert_called_once()
                    self.assertEqual(report["seed_source"], "original")
                    self.assertEqual(np.count_nonzero(positions[self.param.free, 2]), 1)

    def test_screen_has_matched_counts_and_peaks(self):
        with patch.object(guided, "edge_trust", return_value=np.array([.2, 1.])):
            rows = list(matched.screen_directions(self.model, self.x, self.score))
        expected_peaks = height.seed_peak(self.param) * np.array(matched.PEAK_FRACTIONS)
        self.assertEqual(len(rows), 12)
        for source in ("original", "trust"):
            for rank in (1, 2):
                group = [row for row in rows if row["source"] == source and row["rank"] == rank]
                np.testing.assert_array_equal([row["peak_height"] for row in group], expected_peaks)
                self.assertTrue(all(row["original_rayleigh"] < 0 for row in group))

    def test_plan_pairs_both_budgets_and_rotates_arm_order(self):
        rows = list(matched.trial_plan(matched.INSTANCES, matched.WINDOWS, 2))
        self.assertEqual(len(rows), 24)
        for name in ("B_1", "C_1", "D_1"):
            for run, window in (("short", 1.5), ("long", 10.)):
                group = [row for row in rows if row["run"] == run and row["instance"] == name]
                self.assertEqual(len(group), 4)
                self.assertEqual({row["escape_budget_s"] for row in group}, {window})
                self.assertEqual({row["fused"] for row in group}, {run == "short"})
                for method in matched.METHODS:
                    self.assertEqual({row["order"] for row in group if row["method"] == method}, {1, 2})

    def test_matched_arms_charge_trust_and_use_reviewed_planar_recovery(self):
        recovery = []
        improved = self.x.copy()
        improved[self.param.free, 0] = [.35, .65]

        def compute(_param):
            self.now += .02
            return np.ones(2)

        def optimize(_model, seed, value, _deadline):
            return seed, value, 1, "test seed"

        def recover(model, lifted, budget, deadline, *, gradual, polish):
            recovery.append((lifted[:, :2], deadline, gradual, polish))
            budget.offer(improved, "test recovery")
            return []

        with (patch.object(guided, "edge_trust", side_effect=compute),
              patch.object(height, "optimize_lifted", side_effect=optimize),
              patch.object(matched.lifting, "recover_planar", side_effect=recover)):
            for trial in matched.trial_plan(("B_1",), matched.WINDOWS, 1):
                self.now = 4.
                budget, report, elapsed = matched.run_arm(self.model, self.x, self.score, trial)
                positions, cutoff, gradual, polish = recovery[-1]
                np.testing.assert_array_equal(positions, self.x)
                self.assertAlmostEqual(cutoff, 4. + trial["escape_budget_s"] - matched.lifting.FINAL_RESERVE_S)
                self.assertTrue(gradual)
                self.assertIs(polish, matched.short.polish_planar if trial["run"] == "short" else None)
                self.assertAlmostEqual(elapsed, .02 if trial["method"] == "trust-guided" else 0.)
                self.assertEqual(report["status"], "improved")
                np.testing.assert_array_equal(budget.best_x, improved)
                self.assertEqual(budget.best_f, self.param.objective(improved))
        self.assertEqual(len(recovery), 4)


if __name__ == "__main__":
    unittest.main()
