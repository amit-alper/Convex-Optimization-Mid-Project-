"""Controlled-clock checks for the graph prior, adaptive fade, and recipe boundaries."""

from itertools import combinations
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

from pipelines.paths import COURSE, SOLVERS

sys.path[:0] = [str(SOLVERS), str(COURSE)]
import gnc_v5
import gnc_v5_lbfgsb_huber_warmup as huber_warmup
import gnc_v5_lbfgsb_short_lifting as short
import gnc_v5_lbfgsb_trust_early as early
import gnc_v5_lbfgsb_trusted_warmup as trusted_warmup
import problem
from core import budget as clock_budget, pipeline
from core.derivatives import Model
from core.trust import trust_from_scores, trusted_rule
from core.weights import w_geman_mcclure
from initialization import trust_aware
from optimizers import gnc as gnc_module
from refinement import trust_early


def make_instance(noncollinear=False):
    x = np.array([[0., 0.], [1., 0.], [0., 1.], [.35, .55], [.6, .8]])
    anchor = np.arange(3 if noncollinear else 2)
    edges = np.array(list(combinations(range(len(x)), 2)))
    return problem.Instance(
        dict(x0=x, edges=edges, dist=np.linspace(.1, .3, len(edges)),
             anchor=anchor, anchor_pos=x[anchor]),
        dict(kind="test", n=len(x), q=2, loss="huber", delta=.1),
    )


class TrustScheduleTests(unittest.TestCase):
    def setUp(self):
        self.now = 0.
        for module in (clock_budget, gnc_module):
            self.enterContext(patch.object(module, "perf_counter", lambda: self.now))
        self.param = make_instance()
        self.model = Model(self.param)
        self.residual = np.full(self.model.n_edges, 4.)
        self.model.residuals = Mock(return_value=self.residual)
        self.trust = np.linspace(.25, 1., self.model.n_edges)

    def run_rounds(self, *, first_round_time=0., **options):
        weights, rounds = [], []

        def local(m, x, rule, budget, **kwargs):
            weights.append(rule(self.residual))
            if len(weights) == 1:
                self.now += first_round_time
            return x

        def observe(_x, mu, initial_mu, _sub, *, final):
            rounds.append((mu, initial_mu, final))

        def fade(rule, mu, initial_mu):
            return trusted_rule(rule, self.trust ** trust_early.trust_exponent(mu, initial_mu))

        wrapper = Mock(side_effect=fade)
        budget = clock_budget.Budget(self.model, 5., frac=1.)
        _, final_weights = gnc_module.gnc(self.model, self.param.x0, budget, 1., mu_factor=2.,
                                          local=local, wrap_rule=wrapper, observe_round=observe, **options)
        self.assertEqual(len(weights), len(rounds))
        for rule_weights, (mu, initial_mu, _) in zip(weights, rounds, strict=True):
            base = w_geman_mcclure(mu, 1.)(self.residual)
            alpha = np.log2(mu) / np.log2(initial_mu) if mu > 1. else 0.
            np.testing.assert_allclose(rule_weights, base * self.trust ** alpha, rtol=1e-14, atol=0.)
        np.testing.assert_array_equal(final_weights, w_geman_mcclure(1., 1.)(self.residual))
        return rounds, wrapper

    def test_mu_schedule_fades_on_a_log_scale_and_keeps_both_terminal_passes_plain(self):
        rounds, wrapper = self.run_rounds()
        self.assertEqual(rounds, [(mu, 32., False) for mu in (32., 16., 8., 4., 2., 1.)] + [(1., 32., True)])
        self.assertEqual([call.args[1] for call in wrapper.call_args_list], [32., 16., 8., 4., 2.])

    def test_adaptive_jump_to_mu_one_discards_the_prior_immediately(self):
        rounds, wrapper = self.run_rounds(first_round_time=2.)
        self.assertEqual(rounds, [(32., 32., False), (1., 32., False), (1., 32., True)])
        wrapper.assert_called_once()
        self.assertEqual(trust_early.trust_exponent(1., 32.), 0.)

    def test_mu_near_one_uses_actual_value_and_starting_at_one_skips_trust(self):
        rounds, wrapper = self.run_rounds(mu_max=1.0002)
        self.assertEqual([mu for mu, _, _ in rounds], [1.0002, 1., 1.])
        self.assertEqual(wrapper.call_args.args[1:], (1.0002, 1.0002))
        rounds, wrapper = self.run_rounds(mu_max=1.)
        self.assertEqual(rounds, [(1., 1., False), (1., 1., True)])
        wrapper.assert_not_called()

    def test_weight_construction_that_reaches_cutoff_skips_all_local_work(self):
        def finish_at_cutoff(rule, _mu, _initial_mu):
            self.now = 3.
            return rule

        budget = clock_budget.Budget(self.model, 5., frac=1.)
        local, observe = Mock(), Mock()
        x, weights = gnc_module.gnc(self.model, self.param.x0, budget, 1., local=local,
                                     wrap_rule=finish_at_cutoff, observe_round=observe, return_weights=False)
        local.assert_not_called()
        observe.assert_not_called()
        np.testing.assert_array_equal(x, self.param.x0)
        self.assertIsNone(weights)


class EarlyTrustRecipeTests(unittest.TestCase):
    def setUp(self):
        self.now = 0.
        self.enterContext(patch.object(clock_budget, "perf_counter", lambda: self.now))
        self.enterContext(patch.object(gnc_module, "perf_counter", lambda: self.now))
        self.initialize = Mock(side_effect=lambda model, _b: model.param.x0)
        self.steps = [(name, Mock()) for name in (gnc_v5.WARMUP_STAGE, gnc_v5.GNC_STAGE, "polish lm", "polish lbfgsb")]
        self.build = Mock(return_value=(self.initialize, self.steps))

    def test_squared_loss_keeps_the_exact_recipe_and_never_scores_trust(self):
        param = make_instance()
        param.loss = "squared"
        model = Model(param)
        with patch.object(trust_early, "edge_scores") as scores:
            recipes = (
                trust_early.with_early_trust(self.build),
                trust_early.with_early_trust(self.build, trust_initializer=True),
                trust_early.with_early_trust(self.build, fade_gnc=False),
                huber_warmup.with_huber_warmup(self.build),
            )
            for recipe in recipes:
                initialize, steps = recipe(model, 5.)
                self.assertIs(initialize, self.initialize)
                self.assertIs(steps, self.steps)
        scores.assert_not_called()

    def test_warmup_controls_change_only_the_five_iteration_weight_rule(self):
        model = Model(make_instance())
        residuals = np.linspace(-2 * model.delta, 2 * model.delta, model.n_edges)
        scores = np.linspace(0., 1., model.n_edges)
        huber_weights = np.ones_like(residuals)
        outliers = np.abs(residuals) > model.delta
        huber_weights[outliers] = model.delta / np.abs(residuals[outliers])

        for trusted, expected in ((True, trust_from_scores(scores)), (False, huber_weights)):
            with self.subTest(trusted=trusted):
                budget = clock_budget.Budget(model, 5.)
                x = model.param.x0
                with (
                    patch.object(trust_early, "edge_scores", return_value=scores) as analysis,
                    patch.object(gnc_v5, "weighted_lm", return_value=x) as local,
                ):
                    recipe = (trust_early.with_early_trust(self.build, fade_gnc=False) if trusted
                              else huber_warmup.with_huber_warmup(self.build))
                    initialize, steps = recipe(model, 5.)
                    self.assertIs(initialize, self.initialize)
                    self.assertEqual(steps[1:], self.steps[1:])
                    analysis.assert_not_called()
                    self.assertIs(steps[0][1](model, x, budget), x)
                self.assertEqual(analysis.call_count, int(trusted))
                local.assert_called_once()
                m, initial, rule, b = local.call_args.args
                self.assertIs(m, model)
                self.assertIs(initial, x)
                self.assertIs(b, budget)
                self.assertEqual(local.call_args.kwargs, dict(max_iters=5, linear="cg", tag="warmup"))
                np.testing.assert_array_equal(rule(residuals), expected)

    def test_graph_scores_are_reused_for_each_initializer_and_both_early_steps(self):
        for trusted_init, noncollinear in ((False, False), (True, False), (True, True)):
            with self.subTest(trusted_init=trusted_init, noncollinear=noncollinear):
                param = make_instance(noncollinear)
                model = Model(param)
                budget = clock_budget.Budget(model, 5.)
                scores = np.zeros(model.n_edges)
                scores[-1] = 1.
                trust = trust_from_scores(scores)
                weights = []

                def local(m, x, rule, b, **options):
                    self.assertIs(m, model)
                    self.assertIs(b.model.param, param)
                    weights.append((options["tag"], rule(np.zeros_like(scores))))
                    return x

                with (
                    patch.object(trust_early, "edge_scores", return_value=scores) as analysis,
                    patch.object(trust_aware, "edge_scores", side_effect=AssertionError("duplicate scores")),
                    patch.object(trust_aware, "edge_trust", side_effect=AssertionError("duplicate trust")),
                    patch.object(trust_aware, "hop_mds_start", return_value=param.x0) as hop,
                    patch.object(trust_aware, "harmonic_start", return_value=param.x0) as harmonic,
                    patch.object(trust_aware, "spread", return_value=param.x0),
                    patch.object(gnc_v5, "weighted_lm", side_effect=local),
                ):
                    initialize, steps = trust_early.with_early_trust(
                        self.build, trust_initializer=trusted_init,
                    )(model, 5.)
                    x = initialize(model, budget)
                    self.assertEqual(analysis.call_count, int(trusted_init))
                    x = steps[0][1](model, x, budget)
                    steps[1][1](model, x, budget)
                    analysis.assert_called_once_with(param)
                self.assertEqual([step for _, step in steps[2:]], [step for _, step in self.steps[2:]])
                self.assertEqual(weights[0][0], "warmup")
                np.testing.assert_array_equal(weights[0][1], trust)
                np.testing.assert_array_equal(weights[1][1], trust)
                np.testing.assert_array_equal(weights[-1][1], np.ones_like(trust))
                if noncollinear:
                    np.testing.assert_array_equal(harmonic.call_args.kwargs["weights"], trust)
                elif trusted_init:
                    np.testing.assert_array_equal(hop.call_args.kwargs["edge_mask"], scores == 0)
                else:
                    self.assertIs(initialize, self.initialize)
                    hop.assert_not_called()
                    harmonic.assert_not_called()

    def test_interleaved_recipes_keep_independent_trust_vectors(self):
        model = Model(make_instance())
        wrapped = trust_early.with_early_trust(self.build)
        vectors = [np.full(model.n_edges, .25), np.full(model.n_edges, .75)]
        used = []

        def local(m, x, rule, budget, **options):
            used.append(rule(np.zeros(m.n_edges)))
            return x

        with (patch.object(trust_early, "edge_scores", side_effect=vectors) as scores,
              patch.object(gnc_v5, "weighted_lm", side_effect=local)):
            first, second = (wrapped(model, 5.)[1], wrapped(model, 5.)[1])
            budgets = (clock_budget.Budget(model, 5.), clock_budget.Budget(model, 5.))
            for steps, budget in zip((first, second), budgets, strict=True):
                steps[0][1](model, model.param.x0, budget)
            first_round = len(used)
            first[1][1](model, model.param.x0, budgets[0])
            second_round = len(used)
            second[1][1](model, model.param.x0, budgets[1])
        self.assertEqual(scores.call_count, 2)
        np.testing.assert_array_equal(used[first_round], trust_from_scores(vectors[0]))
        np.testing.assert_array_equal(used[second_round], trust_from_scores(vectors[1]))

    def test_scoring_at_upstream_cutoff_skips_remaining_work(self):
        model = Model(make_instance())
        for trusted_init in (False, True):
            with self.subTest(trusted_init=trusted_init):
                self.now = 0.
                budget = clock_budget.Budget(model, 5.)
                budget.deadline -= 1.5

                def score(_param):
                    self.now = budget.deadline
                    return np.zeros(model.n_edges)

                with (
                    patch.object(trust_early, "edge_scores", side_effect=score) as analysis,
                    patch.object(gnc_v5, "weighted_lm") as local,
                    patch.object(trust_aware, "hop_mds_start") as hop,
                ):
                    initialize, steps = trust_early.with_early_trust(
                        self.build, trust_initializer=trusted_init,
                    )(model, 5.)
                    x = initialize(model, budget)
                    x = steps[0][1](model, x, budget)
                    x = steps[1][1](model, x, budget)
                analysis.assert_called_once()
                local.assert_not_called()
                hop.assert_not_called()
                np.testing.assert_array_equal(x, model.param.x0)
                self.assertEqual(budget.deadline, 2.75)

    def test_short_trust_solvers_keep_the_on_time_start_and_original_lift_reserve(self):
        param = make_instance()
        start = problem.project(np.full_like(param.x0, .4), param)

        def score(_param):
            self.now = 2.8
            return np.zeros(len(param.edges))

        def finish(_model, budget, report, *, polish):
            self.assertEqual(budget.deadline, 4.25)
            self.assertIsNone(polish)
            np.testing.assert_array_equal(budget.best_x, start)
            self.assertAlmostEqual(budget.best_f, problem.objective(start, param))
            report["status"] = "checked"

        for solver in (early, trusted_warmup):
            with self.subTest(solver=solver.__name__):
                self.now = 0.
                with (
                    patch.object(pipeline, "perf_counter", lambda: self.now),
                    patch.object(gnc_v5, "choose_start", return_value=start),
                    patch.object(trust_early, "edge_scores", side_effect=score) as analysis,
                    patch.object(gnc_v5, "weighted_lm") as local,
                    patch.object(short, "finish_short_lifting", side_effect=finish),
                ):
                    x, budget = solver.run(param, 5.)
                analysis.assert_called_once_with(param)
                local.assert_not_called()
                np.testing.assert_array_equal(x, start)
                self.assertEqual(budget.lifting_report["status"], "checked")


if __name__ == "__main__":
    unittest.main()
