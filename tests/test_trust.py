"""Check core/trust.py, the Geman-McClure detector, node strain, and the weight-rule LM."""

import sys
import unittest

import numpy as np

from experiments.pipelines.paths import COURSE, SOLVERS


sys.path.insert(0, str(COURSE))
sys.path.insert(0, str(SOLVERS))
import problem
from core.budget_lite import BudgetLite
from core.derivatives import Model
from core.trust import (
    GRAPH_DETECTORS, POSITION_DETECTORS, edge_scores, edge_trust, fading_local, graded_rule, keep_mask,
    squared_rule, suspect_share, trusted_rule,
)
from graph.agreement import node_strain
from optimizers.edge_weighted_lm import local_solver, new_state, run_weighted_lm
from outliers.context import EdgeContext
from outliers.ensemble import score_edges
from outliers.residual_detectors import geman_mcclure_residual
from refinement import prune, recycle


def public(name):
    return problem.load(COURSE / "public" / name)


def random_start(param, seed=0):
    return problem.project(np.random.default_rng(seed).random((param.n, param.q)), param)


class TrustTests(unittest.TestCase):
    def test_edge_trust_matches_the_ensemble_weights(self):
        param = public("B_1.npz")
        x = random_start(param)
        expected = score_edges(EdgeContext(param), list(GRAPH_DETECTORS)).weights(floor=0.05, power=2.0)
        np.testing.assert_allclose(edge_trust(param), expected)
        expected = score_edges(EdgeContext(param, x=x), list(POSITION_DETECTORS)).weights(floor=0.05, power=2.0)
        np.testing.assert_allclose(edge_trust(param, x), expected)

    def test_refinement_modules_reexport_the_same_functions(self):
        param = public("B_1.npz")
        np.testing.assert_allclose(recycle.edge_weights(param), edge_trust(param))
        self.assertIs(prune.keep_mask, keep_mask)
        self.assertIs(prune.edge_scores, edge_scores)

    def test_context_at_reuses_triangles_and_gives_the_same_scores(self):
        param = public("C_1.npz")
        x = random_start(param)
        context = EdgeContext(param)
        triangles = context.triangles
        moved = context.at(x)
        self.assertIs(moved.triangles, triangles)
        np.testing.assert_allclose(edge_scores(param, x, context=context), edge_scores(param, x))

    def test_rules(self):
        param = public("B_1.npz")
        r = np.random.default_rng(3).normal(scale=0.05, size=len(param.edges))
        np.testing.assert_allclose(graded_rule(param)(r), Model(param).huber_weights(r))
        np.testing.assert_array_equal(squared_rule()(r), np.ones_like(r))
        trust = np.linspace(0.05, 1.0, len(r))
        np.testing.assert_allclose(trusted_rule(graded_rule(param), trust)(r), trust * Model(param).huber_weights(r))
        np.testing.assert_array_equal(graded_rule(public("A_1.npz"))(r[:5]), np.ones(5))

    def test_fading_local_fades_to_the_unmodified_rule(self):
        seen = []

        def local(model, x, rule, budget, **options):
            seen.append(rule(np.ones(4)))
            return x

        trust = np.array([0.25, 0.5, 1.0, 1.0])
        wrapped = fading_local(local, trust, rounds=2)
        for _ in range(4):
            wrapped(None, None, squared_rule(), None)
        np.testing.assert_allclose(seen[0], trust)                 # alpha 1
        np.testing.assert_allclose(seen[1], np.sqrt(trust))        # alpha 1/2
        np.testing.assert_allclose(seen[2], np.ones(4))            # alpha 0: rule unchanged
        np.testing.assert_allclose(seen[3], np.ones(4))

    def test_suspect_share_is_near_zero_on_a_and_positive_on_b_to_d(self):
        self.assertLess(suspect_share(public("A_1.npz")), 0.02)
        for name in ("B_1.npz", "C_1.npz", "D_1.npz"):
            with self.subTest(name=name):
                self.assertGreater(suspect_share(public(name)), 0.1)


class GemanMcClureDetectorTests(unittest.TestCase):
    def test_abstains_without_positions(self):
        param = public("B_1.npz")
        self.assertTrue(np.all(np.isnan(geman_mcclure_residual(EdgeContext(param)))))

    def test_matches_one_minus_the_gnc_weight(self):
        param = public("B_1.npz")
        x = random_start(param)
        r = param.residuals(x)
        c2 = (2.0 * param.delta) ** 2
        score = geman_mcclure_residual(EdgeContext(param, x=x))
        np.testing.assert_allclose(score, 1.0 - (c2 / (c2 + r * r)) ** 2)
        order = np.argsort(np.abs(r))
        self.assertTrue(np.all(np.diff(score[order]) >= -1e-15))   # grows with |r|

    def test_is_registered_and_runs_in_the_ensemble(self):
        param = public("A_1.npz")
        scores = score_edges(EdgeContext(param, x=random_start(param)))
        self.assertIn("geman_mcclure_residual", scores.names)
        self.assertTrue(np.all((scores.combined >= 0) & (scores.combined <= 1)))


class NodeStrainTests(unittest.TestCase):
    def test_strain_counts_unfit_trusted_edges_per_node(self):
        param = public("B_1.npz")
        x = random_start(param)
        trusted = edge_scores(param) < 0.3
        unfit, strain = node_strain(param, x, trusted)
        expected_unfit = trusted & (np.abs(param.residuals(x)) > param.delta)
        np.testing.assert_array_equal(unfit, expected_unfit)
        incident = np.bincount(param.edges[trusted].ravel(), minlength=param.n)
        bad = np.bincount(param.edges[expected_unfit].ravel(), minlength=param.n)
        np.testing.assert_allclose(strain, bad / np.maximum(incident, 1))
        self.assertTrue(np.all((strain >= 0) & (strain <= 1)))


class WeightRuleLMTests(unittest.TestCase):
    def test_graded_rule_lowers_the_official_objective(self):
        param = public("B_1.npz")
        x0 = random_start(param)
        x = run_weighted_lm(param, 1.0, x0=x0, weight_rule=graded_rule(param))
        self.assertLess(problem.objective(x, param), problem.objective(x0, param))
        self.assertEqual(param.violation(x), 0)

    def test_max_iters_caps_accepted_iterations(self):
        param = public("B_1.npz")
        state = new_state()
        run_weighted_lm(param, 5.0, x0=random_start(param), weight_rule=squared_rule(), max_iters=3, state=state)
        self.assertLessEqual(state["iterations"], 3)
        self.assertGreater(state["iterations"], 0)

    def test_local_solver_offers_its_point_to_the_budget(self):
        param = public("B_1.npz")
        budget = BudgetLite(param, 1.0)
        local = local_solver()
        x = local(Model(param), random_start(param), graded_rule(param), budget, max_iters=5, tag="lm")
        self.assertEqual(budget.best_tag, "lm")
        self.assertAlmostEqual(budget.best_f, problem.objective(x, param))

    def test_default_path_is_unchanged_without_a_rule(self):
        param = public("A_1.npz")
        x0 = random_start(param)
        a = run_weighted_lm(param, 5.0, x0=x0, max_iters=4)
        b = run_weighted_lm(param, 5.0, x0=x0, edge_weights=np.ones(len(param.edges)), max_iters=4)
        np.testing.assert_array_equal(a, b)


if __name__ == "__main__":
    unittest.main()
