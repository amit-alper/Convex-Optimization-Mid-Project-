"""Exercise the experimental initializer and its handoff to the reviewed solver."""

from itertools import combinations
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

from pipelines.paths import COURSE, SOLVERS

sys.path.insert(0, str(COURSE))
sys.path.insert(0, str(SOLVERS))
import gnc_v5_lbfgsb as upstream
import gnc_v5_lbfgsb_repeated_lifting as repeated
import gnc_v5_lbfgsb_short_lifting as short
import gnc_v5_lbfgsb_trust_initializer as experimental
import gnc_v5_lbfgsb_trust_initializer_trial as trial
import problem
from core import budget as clock_budget, pipeline
from core.derivatives import Model
from initialization import trust_aware


def instance(edges, anchors=(0, 1), anchor_pos=((0., 0.), (1., 0.))):
    edges = np.asarray(edges)
    n = int(edges.max()) + 1
    x0 = np.full((n, 2), .6)
    x0[list(anchors)] = anchor_pos
    return problem.Instance(
        dict(x0=x0, edges=edges, dist=np.linspace(.1, .3, len(edges)),
             anchor=np.asarray(anchors), anchor_pos=np.asarray(anchor_pos)),
        dict(kind="test", n=n, q=2, loss="huber", delta=.1),
    )


class TrustInitializerTests(unittest.TestCase):
    def setUp(self):
        self.now = 0.
        for module in (clock_budget, pipeline):
            self.enterContext(patch.object(module, "perf_counter", lambda: self.now))
        self.param = instance(list(combinations(range(5), 2)))

    def test_only_the_start_is_replaced_and_only_for_planar_huber(self):
        initialize = Mock()
        steps = [("warmup", Mock()), ("gnc", Mock()), ("polish", Mock())]
        build = Mock(return_value=(initialize, steps))
        for loss, q, enabled, changed in (
            ("huber", 2, True, True),
            ("huber", 2, False, False),
            ("huber", 3, True, False),
            ("squared", 2, True, False),
        ):
            with self.subTest(loss=loss, q=q, enabled=enabled):
                self.param.loss, self.param.q = loss, q
                with patch.object(experimental.combined, "run") as run:
                    experimental.run(self.param, 5., trust_initializer=enabled)
                wrap_recipe = run.call_args.kwargs["wrap_recipe"]
                start, selected = wrap_recipe(build)(object(), 5.)
                self.assertIs(selected, steps)
                self.assertEqual(start is not initialize, changed)

    def test_initializer_is_disabled_by_default_and_the_trial_opts_in(self):
        with patch.object(experimental.combined, "run", return_value=(self.param.x0, None)) as run:
            for entry in (experimental.run, experimental.solve, experimental.solver):
                entry(self.param, 5.)
                self.assertIs(run.call_args.kwargs["wrap_recipe"], experimental.pass_through)
            for entry in (trial.run, trial.solve, trial.solver):
                entry(self.param, 5.)
                self.assertIs(run.call_args.kwargs["wrap_recipe"], experimental.with_trust_initializer)

    def test_mask_is_local_to_initialization_at_both_official_budgets(self):
        param = self.param
        edges, dist = param.edges.copy(), param.dist.copy()
        scores = np.zeros(len(edges))
        scores[-1] = 1.
        candidate = problem.project(np.full((param.n, 2), .4), param)
        fallback = Mock(return_value=param.x0)

        for limit, upstream_deadline, final_deadline in ((5., 2.75, 4.25), (20., 17., 17.)):
            def hop_start(actual, *, edge_mask, deadline):
                self.assertIs(actual, param)
                np.testing.assert_array_equal(edge_mask, scores < .7)
                self.assertEqual(deadline, upstream_deadline)
                return candidate

            def warmup(model, x, budget):
                self.assertIs(model, build.call_args.args[0])
                self.assertIs(model.param, param)
                self.assertEqual(model.n_edges, len(edges))
                self.assertAlmostEqual(budget.log[0][2], problem.objective(x, param))
                np.testing.assert_array_equal(x, candidate)
                return x

            def lift(model, budget, report, *, polish):
                self.assertIs(model.param, param)
                self.assertEqual(budget.deadline, final_deadline)
                report["status"] = "checked"

            steps = [("warmup", Mock(side_effect=warmup)), ("polish", lambda _m, x, _b: x)]
            with (
                self.subTest(limit=limit),
                patch.object(upstream, "original_recipe", return_value=(fallback, steps)) as build,
                patch.object(trust_aware, "edge_scores", return_value=scores),
                patch.object(trust_aware, "hop_mds_start", side_effect=hop_start) as hop,
                patch.object(short, "finish_short_lifting", side_effect=lift),
                patch.object(repeated, "finish_repeated_lifting", side_effect=lift),
            ):
                x, budget = experimental.run(param, limit, trust_initializer=True)
                hop.assert_called_once()
                steps[0][1].assert_called_once()
                self.assertIn("warmup", [tag for _, tag, _ in budget.log])
                self.assertEqual(budget.initialization_method, "masked-hop-mds")
                self.assertEqual(budget.lifting_report["status"], "checked")
                np.testing.assert_array_equal(x, candidate)
                np.testing.assert_array_equal(param.edges, edges)
                np.testing.assert_array_equal(param.dist, dist)
        fallback.assert_not_called()

    def test_mask_that_splits_a_component_uses_the_original_start(self):
        edges = list(combinations(range(4), 2)) + list(combinations(range(4, 8), 2)) + [(3, 4)]
        param = instance(edges, anchors=(0, 7))
        model = Model(param)
        scores = np.zeros(len(edges))
        scores[-1] = 1.
        budget = clock_budget.Budget(model, 5.)
        fallback = Mock(return_value=param.x0)
        with (
            patch.object(trust_aware, "edge_scores", return_value=scores),
            patch.object(trust_aware, "hop_mds_start") as masked,
        ):
            x = trust_aware.trust_aware_start(model, budget, fallback=fallback, spread_min=.1)
        self.assertIs(x, param.x0)
        self.assertEqual(budget.initialization_method, "unmasked-hop-mds")
        fallback.assert_called_once_with(model, budget)
        masked.assert_not_called()

    def test_weighted_harmonic_is_followed_by_original_spread(self):
        param = instance(self.param.edges, anchors=(0, 1, 2), anchor_pos=((0., 0.), (1., 0.), (0., 1.)))
        model = Model(param)
        budget = clock_budget.Budget(model, 5.)
        weights = np.linspace(.1, 1., model.n_edges)
        harmonic = problem.project(np.full((param.n, 2), .4), param)
        spread = problem.project(np.full((param.n, 2), .5), param)
        fallback = Mock()
        with (
            patch.object(trust_aware, "edge_trust", return_value=weights) as trust,
            patch.object(trust_aware, "harmonic_start", return_value=harmonic) as start,
            patch.object(trust_aware, "spread", return_value=spread) as expand,
        ):
            x = trust_aware.trust_aware_start(model, budget, fallback=fallback, spread_min=.1)
        self.assertIs(x, spread)
        self.assertEqual(budget.initialization_method, "weighted-harmonic-spread")
        trust.assert_called_once_with(param)
        start.assert_called_once_with(param, weights=weights, budget=budget)
        expand.assert_called_once_with(param, harmonic, budget)
        fallback.assert_not_called()

    def test_trust_analysis_consumes_the_active_deadline(self):
        noncollinear = instance(self.param.edges, anchors=(0, 1, 2),
                                anchor_pos=((0., 0.), (1., 0.), (0., 1.)))
        for param, analysis in ((self.param, "edge_scores"), (noncollinear, "edge_trust")):
            with self.subTest(analysis=analysis):
                self.now = 0.
                model = Model(param)
                budget = clock_budget.Budget(model, 5.)
                budget.deadline -= short.ESCAPE_BUDGET_S
                fallback = Mock()

                def finish_scoring(_param):
                    self.now = budget.deadline
                    return np.ones(model.n_edges)

                with (
                    patch.object(trust_aware, analysis, side_effect=finish_scoring) as analyze,
                    patch.object(trust_aware, "keep_mask") as keep,
                    patch.object(trust_aware, "harmonic_start") as start,
                ):
                    x = trust_aware.trust_aware_start(model, budget, fallback=fallback, spread_min=.1)
                analyze.assert_called_once_with(param)
                np.testing.assert_array_equal(x, param.x0)
                self.assertEqual(budget.deadline, 2.75)
                self.assertEqual(budget.initialization_method, "deadline-fallback")
                keep.assert_not_called()
                start.assert_not_called()
                fallback.assert_not_called()


if __name__ == "__main__":
    unittest.main()
