"""Check the weighted model, weighted LM, trusted MDS, recycling, and the trust_recycle solver."""

import sys
import unittest
from time import perf_counter

import numpy as np

from experiments.pipelines.convergence_trace import Trace
from experiments.pipelines.paths import COURSE, SOLVERS


sys.path.insert(0, str(COURSE))
sys.path.insert(0, str(SOLVERS))
import research.mds_lm as mds_lm
import problem
import research.trust_recycle as trust_recycle
from core.derivatives import Model
from core.weighted import WeightedModel
from initialization.trusted_mds import trusted_mds_start, trusted_path_distances
from initialization.mds import shortest_path_distances
from optimizers.edge_weighted_lm import new_state, run_weighted_lm
from refinement.recycle import edge_weights, recycle


def public(name):
    return problem.load(COURSE / "public" / name)


class WeightedModelTests(unittest.TestCase):
    def test_unit_weights_match_the_official_objective_and_gradient(self):
        for filename in ("A_1.npz", "B_1.npz"):
            with self.subTest(filename=filename):
                param = public(filename)
                x = problem.project(np.random.default_rng(1).random((param.n, param.q)), param)
                weighted, plain = WeightedModel(param), Model(param)
                self.assertAlmostEqual(weighted.objective(x), problem.objective(x, param), places=15)
                np.testing.assert_allclose(weighted.gradient(x), plain.gradient(x), atol=1e-15)

    def test_weighted_gradient_matches_central_differences(self):
        param = public("B_1.npz")
        rng = np.random.default_rng(2)
        weights = rng.random(len(param.edges))
        model = WeightedModel(param, weights)
        x = problem.project(rng.random((param.n, param.q)), param)
        grad = model.gradient(x)
        for node in rng.choice(param.free, 5, replace=False):
            for c in range(param.q):
                step = np.zeros_like(x)
                step[node, c] = 1e-7
                numeric = (model.objective(x + step) - model.objective(x - step)) / 2e-7
                self.assertAlmostEqual(grad[node, c], numeric, delta=1e-6 * max(1.0, abs(numeric)))

    def test_rejects_wrong_weights(self):
        param = public("A_1.npz")
        with self.assertRaises(ValueError):
            WeightedModel(param, np.ones(3))
        with self.assertRaises(ValueError):
            WeightedModel(param, -np.ones(len(param.edges)))


class WeightedLMTests(unittest.TestCase):
    def test_decreases_the_weighted_objective_and_stays_feasible(self):
        param = public("A_1.npz")
        weights = np.random.default_rng(3).random(len(param.edges))
        state = new_state()
        x = run_weighted_lm(param, 0.5, edge_weights=weights, state=state)
        model = WeightedModel(param, weights)
        self.assertLess(model.objective(x), model.objective(problem.project(param.x0, param)))
        self.assertEqual(param.violation(x), 0)
        self.assertGreater(state["iterations"], 0)

    def test_honors_its_time_budget(self):
        param = public("C_1.npz")
        started = perf_counter()
        run_weighted_lm(param, 0.3)
        self.assertLess(perf_counter() - started, 0.6)

    def test_zero_time_returns_the_projected_start(self):
        param = public("A_1.npz")
        np.testing.assert_array_equal(run_weighted_lm(param, 0.0), problem.project(param.x0, param))


class TrustedMDSTests(unittest.TestCase):
    def test_unit_weights_give_the_baseline_paths(self):
        param = public("A_1.npz")
        np.testing.assert_allclose(
            trusted_path_distances(param, np.ones(len(param.edges))), shortest_path_distances(param),
        )

    def test_suspect_edge_no_longer_shortcuts(self):
        param = public("A_1.npz")
        weights = np.ones(len(param.edges))
        weights[0] = 0.05
        i, j = param.edges[0]
        self.assertGreater(trusted_path_distances(param, weights)[i, j], param.dist[0] * 1.0001 - 1e-12)

    def test_start_is_feasible_or_none_when_out_of_time(self):
        param = public("B_1.npz")
        weights = edge_weights(param)
        x = trusted_mds_start(param, weights)
        self.assertEqual(param.violation(x), 0)
        self.assertIsNone(trusted_mds_start(param, weights, deadline=perf_counter()))


class RecycleTests(unittest.TestCase):
    def test_stages_end_with_the_polish_and_respect_the_deadline(self):
        param = public("A_1.npz")
        weights = edge_weights(param)
        start = problem.project(param.x0, param)
        deadline = perf_counter() + 0.5
        stages = recycle(param, start, deadline, weights, cycles=2)
        self.assertLess(perf_counter(), deadline + 0.1)
        self.assertEqual([label for label, _ in stages], ["cycle 1", "cycle 2", "polish"])
        for _, x in stages:
            self.assertEqual(param.violation(x), 0)

    def test_weights_use_residuals_only_with_positions(self):
        param = public("B_1.npz")
        graph_only = edge_weights(param)
        with_positions = edge_weights(param, problem.project(param.x0, param))
        self.assertTrue(np.all((graph_only > 0) & (graph_only <= 1)))
        self.assertFalse(np.allclose(graph_only, with_positions))


class SolverTests(unittest.TestCase):
    def test_solvers_return_feasible_points_better_than_x0_on_time(self):
        for module in (trust_recycle, mds_lm):
            for filename in ("A_1.npz", "D_1.npz"):
                with self.subTest(solver=module.__name__, filename=filename):
                    param = public(filename)
                    started = perf_counter()
                    x = module.solver(param, 2.0)
                    self.assertLess(perf_counter() - started, 2.0)
                    self.assertEqual(param.violation(problem.project(x, param)), 0)
                    self.assertLess(problem.objective(x, param), problem.objective(param.x0, param))

    def test_trace_records_monotone_time(self):
        param = public("A_1.npz")
        trace = Trace("A_1.npz", "trust_recycle")
        trust_recycle.solve(param, 1.0, record=trace.record)
        self.assertGreaterEqual(len(trace.positions), 2)
        self.assertTrue(np.all(np.diff(trace.elapsed_s) >= 0))


if __name__ == "__main__":
    unittest.main()
