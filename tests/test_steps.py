"""Check the GNC-pipeline protocol pieces: BudgetLite, refinement steps, and trusted starts."""

import sys
import unittest
from time import perf_counter

import numpy as np

from experiments.pipelines.paths import COURSE, SOLVERS


sys.path.insert(0, str(COURSE))
sys.path.insert(0, str(SOLVERS))
import problem
from core.budget_lite import BudgetLite
from core.derivatives import Model
from core.trust import edge_trust, graded_rule
from initialization.baseline_initialization import from_x0
from initialization.trusted_starts import best_of_starts, trust_inputs, trusted_mds_init
from optimizers.edge_weighted_lm import local_solver, new_state
from outliers.context import EdgeContext
from refinement.steps import prune_reweight, reweighted_cycles, trust_reweight, trusted_warmup


def public(name):
    return problem.load(COURSE / "public" / name)


def assert_feasible(test, param, x):
    test.assertEqual(x.shape, (param.n, param.q))
    test.assertTrue(np.all(np.isfinite(x)))
    test.assertEqual(param.violation(x), 0)


class BudgetLiteTests(unittest.TestCase):
    def test_share_ends_earlier_and_offers_reach_the_parent(self):
        param = public("A_1.npz")
        budget = BudgetLite(param, 10.0)
        sub = budget.share(0.1)
        self.assertLess(sub.deadline, budget.deadline)
        self.assertLessEqual(sub.remaining(), 1.0 + 1e-3)
        worse, better = param.x0, from_x0(param)
        sub.offer(worse, "x0 raw")
        sub.offer(better, "x0")
        self.assertEqual(budget.best_f, problem.objective(problem.project(better, param), param))

    def test_expired_budget_refuses_offers(self):
        param = public("A_1.npz")
        budget = BudgetLite(param, 0.0)
        self.assertTrue(budget.expired())
        self.assertEqual(budget.offer(from_x0(param)), np.inf)
        self.assertIsNone(budget.best_x)


class StepTests(unittest.TestCase):
    def test_trusted_warmup_runs_at_most_iters_iterations(self):
        param = public("B_1.npz")
        state = new_state()
        budget = BudgetLite(param, 5.0)
        x = trusted_warmup(Model(param), from_x0(param), budget, local=local_solver(state),
                           trust=edge_trust(param), iters=3)
        assert_feasible(self, param, x)
        self.assertLessEqual(state["iterations"], 3)
        self.assertEqual(budget.best_tag, "trusted warmup")

    def test_reweighted_cycles_respect_the_budget_and_offer_points(self):
        param = public("B_1.npz")
        context = EdgeContext(param)
        for name, reweight in (("trust", trust_reweight(context)), ("prune", prune_reweight(context))):
            with self.subTest(reweight=name):
                budget = BudgetLite(param, 1.0)
                started = perf_counter()
                x = reweighted_cycles(Model(param), from_x0(param), budget, local=local_solver(),
                                      base_rule=graded_rule(param), reweight=reweight)
                self.assertLess(perf_counter() - started, 1.0)
                assert_feasible(self, param, x)
                self.assertEqual([tag for _, tag, _ in budget.log], ["cycle 1", "cycle 2", "cycle 3"])

    def test_prune_once_keeps_its_first_mask(self):
        param = public("B_1.npz")
        reweight = prune_reweight(rescore=False)
        first = reweight(param, None)
        np.testing.assert_array_equal(reweight(param, from_x0(param)), first)
        self.assertTrue(set(np.unique(first)) <= {0.0, 1.0})


class StartTests(unittest.TestCase):
    def test_trusted_mds_init_returns_a_feasible_layout(self):
        param = public("B_1.npz")
        x = trusted_mds_init(Model(param), BudgetLite(param, 5.0))
        assert_feasible(self, param, x)
        self.assertFalse(np.array_equal(x, from_x0(param)))

    def test_trusted_mds_init_falls_back_to_x0_when_expired(self):
        param = public("B_1.npz")
        np.testing.assert_array_equal(trusted_mds_init(Model(param), BudgetLite(param, 0.0)), from_x0(param))

    def test_trust_inputs_fit_the_pipeline_starts(self):
        param = public("C_1.npz")
        trust, keep = trust_inputs(param)
        self.assertEqual(trust.shape, (len(param.edges),))
        self.assertTrue(np.all((trust >= 0.05) & (trust <= 1.0)))
        self.assertEqual(keep.dtype, bool)
        self.assertGreater(keep.mean(), 0.5)

    def test_best_of_starts_returns_the_best_offered_start(self):
        param = public("B_1.npz")
        model = Model(param)
        starts = [("x0", lambda m, b: from_x0(m.param)), ("trusted mds", trusted_mds_init)]
        budget = BudgetLite(param, 5.0)
        x = best_of_starts(starts)(model, budget)
        assert_feasible(self, param, x)
        values = {tag: value for _, tag, value in budget.log}
        self.assertEqual(set(values), {"start x0", "start trusted mds"})
        self.assertAlmostEqual(problem.objective(x, param), min(values.values()))

    def test_best_of_starts_with_no_time_returns_x0(self):
        param = public("B_1.npz")
        x = best_of_starts([("mds", trusted_mds_init)])(Model(param), BudgetLite(param, 0.0))
        np.testing.assert_array_equal(x, problem.project(param.x0, param))


if __name__ == "__main__":
    unittest.main()
