"""Controlled-clock regressions for upstream cutoffs and incumbent retention."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np

from pipelines.paths import COURSE, SOLVERS

sys.path.insert(0, str(COURSE))
sys.path.insert(0, str(SOLVERS))
import gnc_v5_lbfgsb_combined_lifting as combined
import gnc_v5_lbfgsb_lifting as integrated
import gnc_v5_lbfgsb_short_lifting as short
import problem
from core import budget as clock_budget, pipeline
from core.budget import Budget
from core.derivatives import Model
from core.weights import w_geman_mcclure, w_squared
from initialization import hop_mds, rubber_band
from optimizers import bb_pgd, dimension_lifting, gnc, weighted_lm


class PipelineDeadlineTests(unittest.TestCase):
    def setUp(self):
        self.start = np.array([[0., 0.], [.8, 0.], [.9, 0.]])
        self.better = np.array([[0., 0.], [.2, 0.], [.4, 0.]])
        self.param = problem.Instance(
            dict(x0=self.start, edges=np.array([(0, 1), (1, 2)]), dist=np.array([.2, .2]),
                 anchor=np.array([0]), anchor_pos=self.start[:1]),
            dict(kind="test", n=3, q=2, loss="huber", delta=.1),
        )
        self.model = Model(self.param)
        self.now = 0.
        for module in (clock_budget, pipeline, gnc, bb_pgd, hop_mds, integrated, dimension_lifting):
            self.enterContext(patch.object(module, "perf_counter", lambda: self.now))

    def test_nested_offer_checks_before_projection_and_after_score(self):
        record = Mock()
        budget = Budget(self.model, 8., frac=1., record=record)
        child = budget.share(.5).share(.5)
        budget.offer(self.start, "incumbent")

        def slow_score(x):
            self.now = child.deadline
            return problem.objective(x, self.param)

        self.now = 1.
        with patch.object(self.model, "objective", side_effect=slow_score) as score:
            self.assertEqual(child.offer(self.better, "late evaluation"), np.inf)
            self.assertEqual(child.offer(self.better, "expired child"), np.inf)
            score.assert_called_once()
        self.assertFalse(budget.expired())
        self.assertEqual(budget.best_tag, "incumbent")
        self.assertEqual([tag for _, tag, _ in budget.log], ["incumbent"])
        record.assert_called_once()

    def test_offer_does_not_score_if_projection_uses_the_remaining_time(self):
        budget = Budget(self.model, 4., frac=1.)
        child = budget.share(.5)

        def slow_projection(x, param):
            self.now = child.deadline
            return problem.project(x, param)

        with (
            patch.object(clock_budget, "project", side_effect=slow_projection),
            patch.object(self.model, "objective", wraps=self.model.objective) as score,
        ):
            self.assertEqual(child.offer(self.better), np.inf)
        score.assert_not_called()
        self.assertIsNone(budget.best_x)

    def test_cached_scores_use_completion_time_for_child_and_parent_cutoffs(self):
        budget = Budget(self.model, 8., frac=1.)
        child = budget.share(.5).share(.5)
        budget.offer(self.start, "incumbent")
        score = self.model.objective(self.better)
        self.now = 8.
        self.assertEqual(child.offer_scored(self.better, score, evaluated_at=2.), np.inf)
        self.assertEqual(child.offer_scored(self.better, score), np.inf)
        self.assertEqual(budget.offer_scored(self.better, score, evaluated_at=8.), np.inf)
        self.assertEqual(budget.best_tag, "incumbent")

        self.assertEqual(child.offer_scored(self.better, score, "cached", evaluated_at=1.5), score)
        np.testing.assert_array_equal(budget.best_x, self.better)
        self.assertEqual(budget.log[-1], (1.5, "cached", score))

    def test_inherited_incumbent_at_zero_budget_does_not_admit_new_scores(self):
        score = self.model.objective(self.start)
        improved_score = self.model.objective(self.better)
        budget = Budget(self.model, 0., frac=1., incumbent=(self.start, score))
        with patch.object(self.model, "objective") as objective:
            self.assertEqual(budget.offer(self.better), np.inf)
        objective.assert_not_called()
        self.assertEqual(budget.offer_scored(self.better, improved_score, evaluated_at=self.now), np.inf)
        self.assertEqual(budget.best_f, score)
        self.assertEqual(budget.best_tag, "incumbent")
        self.assertEqual(budget.log, [])
        np.testing.assert_array_equal(budget.best_x, self.start)

    def test_lm_discards_late_iterates_before_parent_rescoring_or_next_stage(self):
        delta = self.model.to_vector(self.better) - self.model.to_vector(self.start)
        objective, residuals = self.model.objective, self.model.residuals

        for phase in ("solve", "trial", "score"):
            with self.subTest(phase=phase):
                self.now = 0.
                trial_residuals, trial_scores = [], []
                observed = []

                def solve(*_args, **_kwargs):
                    if phase == "solve":
                        self.now = 5.
                    return delta

                def evaluate_residuals(x):
                    if not np.array_equal(x, self.start):
                        trial_residuals.append(self.now)
                        if phase == "trial":
                            self.now = 5.
                    return residuals(x)

                def evaluate_objective(x):
                    if not np.array_equal(x, self.start):
                        trial_scores.append(self.now)
                        if phase == "score":
                            self.now = 5.
                    return objective(x)

                def estimate(model, x, budget):
                    return weighted_lm.weighted_lm(model, x, w_squared(), budget.share(.5),
                                                  max_iters=1, linear="cg")

                def next_stage(_model, x, _budget):
                    observed.append(x.copy())
                    return x

                def recipe(_model, _limit):
                    return lambda _m, _b: self.start, [("lm", estimate), ("next", next_stage)]

                with (
                    patch.object(pipeline, "Model", return_value=self.model),
                    patch.dict(weighted_lm.LINEAR_SOLVERS, cg=solve),
                    patch.object(self.model, "residuals", side_effect=evaluate_residuals),
                    patch.object(self.model, "objective", side_effect=evaluate_objective),
                    patch.object(self.model, "jacobian", wraps=self.model.jacobian) as jacobian,
                ):
                    result, budget = pipeline.solve(self.param, 10., recipe, frac=1.)
                np.testing.assert_array_equal(result, self.start)
                np.testing.assert_array_equal(observed, [self.start])
                self.assertEqual(budget.best_tag, "init")
                self.assertEqual(len(trial_residuals), {"solve": 0, "trial": 1, "score": 2}[phase])
                self.assertEqual(len(trial_scores), int(phase == "score"))
                jacobian.assert_called_once()

    def test_lm_stops_between_assembly_operations_at_child_cutoff(self):
        steps = ("weights", "weight matrix", "weighted Jacobian", "normal matrix",
                 "CSR conversion", "gradient", "damping diagonal", "solve")
        delta = self.model.to_vector(self.better) - self.model.to_vector(self.start)
        for cutoff in (*steps[:-1], None):
            with self.subTest(cutoff=cutoff):
                self.now = 0.
                budget = Budget(self.model, 2., frac=1.)
                child = budget.share(.5)
                calls = []

                def operation(name, result):
                    def run(*_args, **_kwargs):
                        calls.append(name)
                        if name == cutoff:
                            self.now = child.deadline
                        return result
                    return run

                jacobian, diagonal, weighted = MagicMock(), MagicMock(), MagicMock()
                normal, csr = Mock(), Mock()
                weights = operation("weights", np.ones(len(self.param.edges)))
                matrix = operation("weight matrix", diagonal)
                diagonal.__matmul__.side_effect = operation("weighted Jacobian", weighted)
                jacobian.T.__matmul__.side_effect = operation("normal matrix", normal)
                normal.tocsr.side_effect = operation("CSR conversion", csr)
                weighted.T.__matmul__.side_effect = operation("gradient", np.zeros(self.model.n_vars))
                csr.diagonal.side_effect = operation("damping diagonal", np.ones(self.model.n_vars))
                solve = operation("solve", delta)

                with (
                    patch.object(self.model, "jacobian", return_value=jacobian),
                    patch.object(weighted_lm.sp, "diags", side_effect=matrix),
                    patch.dict(weighted_lm.LINEAR_SOLVERS, cg=solve),
                ):
                    x = weighted_lm.weighted_lm(self.model, self.start, weights, child,
                                                max_iters=1, linear="cg")
                if cutoff is None:
                    self.assertEqual(calls, list(steps))
                    np.testing.assert_allclose(x, self.better, atol=1e-15, rtol=0.)
                else:
                    self.assertEqual(calls, list(steps[:steps.index(cutoff) + 1]))
                    np.testing.assert_array_equal(x, self.start)
                    self.assertIsNone(budget.best_x)

    def test_lm_keeps_on_time_iterate_if_next_linearization_overruns(self):
        budget = Budget(self.model, 2., frac=1.)
        delta = self.model.to_vector(self.better) - self.model.to_vector(self.start)
        jacobian = self.model.jacobian

        def linearize(x):
            if not np.array_equal(x, self.start):
                self.now = budget.deadline
            return jacobian(x)

        def solve(*_args, **_kwargs):
            self.now = 1.
            return delta

        with (
            patch.dict(weighted_lm.LINEAR_SOLVERS, cg=Mock(side_effect=solve)),
            patch.object(self.model, "jacobian", side_effect=linearize),
        ):
            result = weighted_lm.weighted_lm(self.model, self.start, w_squared(), budget,
                                             max_iters=2, linear="cg")
        np.testing.assert_allclose(result, self.better, atol=1e-15, rtol=0.)
        np.testing.assert_array_equal(budget.best_x, result)
        self.assertEqual(budget.log[-1][0], 1.)

    def test_gnc_expiry_skips_final_pass_and_unrequested_weights(self):
        budget = Budget(self.model, 10., frac=1.)

        def inner(_model, x, _weights, sub, **_kwargs):
            self.now = sub.deadline
            return x

        with (
            patch.object(self.model, "residuals", wraps=self.model.residuals) as residuals,
            patch.object(self.model, "jacobian", wraps=self.model.jacobian) as jacobian,
        ):
            local = Mock(side_effect=inner)
            x, weights = gnc.gnc(self.model, self.start, budget, .2, local=local, return_weights=False)
        self.assertIsNone(weights)
        np.testing.assert_array_equal(x, self.start)
        local.assert_called_once()
        self.assertEqual(local.call_args.kwargs["max_iters"], 3)
        residuals.assert_called_once()
        jacobian.assert_not_called()

    def test_gnc_expired_setup_and_standalone_diagnostics(self):
        budget = Budget(self.model, 1., frac=1.)
        residuals = self.model.residuals
        local = Mock()

        def slow_setup(x):
            self.now = budget.deadline
            return residuals(x)

        with patch.object(self.model, "residuals", side_effect=slow_setup) as evaluate:
            x, weights = gnc.gnc(self.model, self.start, budget, .2, local=local, return_weights=False)
            _, second_weights = gnc.gnc(self.model, self.start, budget, .2, local=local, return_weights=False)
            evaluate.assert_called_once()
        self.assertIsNone(weights)
        self.assertIsNone(second_weights)
        np.testing.assert_array_equal(x, self.start)
        x, weights = gnc.gnc(self.model, self.start, budget, .2, local=local)
        local.assert_not_called()
        np.testing.assert_array_equal(weights, w_geman_mcclure(1., .2)(residuals(x)))

    def test_hop_mds_checks_after_paths_and_before_landmark_pseudoinverse(self):
        def slow_paths(*_args, **_kwargs):
            self.now = 1.
            return np.zeros((3, 3))

        with (
            patch.object(hop_mds, "shortest_path", side_effect=slow_paths),
            patch.object(hop_mds, "classical_mds") as embed,
        ):
            np.testing.assert_array_equal(hop_mds.hop_mds_start(self.param, deadline=1.), self.start)
        embed.assert_not_called()

        def slow_embedding(*_args):
            self.now = 1.
            return np.zeros((2, 2))

        self.now = 0.
        with (
            patch.object(hop_mds, "shortest_path", return_value=np.zeros((2, 3))),
            patch.object(hop_mds, "classical_mds", side_effect=slow_embedding),
            patch.object(hop_mds.np.linalg, "pinv") as pinv,
            patch.object(hop_mds, "align_to_anchors") as align,
        ):
            result = hop_mds.hop_mds_start(self.param, landmarks=2, deadline=1.)
        np.testing.assert_array_equal(result, self.start)
        pinv.assert_not_called()
        align.assert_not_called()

    def test_harmonic_late_factorization_or_solve_stops_before_next_call(self):
        budget = Budget(self.model, 1., frac=1.)

        for phase in ("factorization", "first coordinate"):
            with self.subTest(phase=phase):
                self.now = 0.

                def slow_solve(rhs):
                    self.now = budget.deadline
                    return np.zeros_like(rhs)

                lu = Mock()
                lu.solve.side_effect = slow_solve

                def factor(_system):
                    if phase == "factorization":
                        self.now = budget.deadline
                    return lu

                with (
                    patch.object(rubber_band.spla, "splu", side_effect=factor) as splu,
                    patch.object(rubber_band, "two_hop_pairs") as pairs,
                ):
                    x = rubber_band.spread_rubber_band_start(self.param, budget)
                np.testing.assert_array_equal(x, self.start)
                splu.assert_called_once()
                self.assertEqual(lu.solve.call_count, int(phase == "first coordinate"))
                pairs.assert_not_called()

    def test_two_hop_sampling_stops_between_rows(self):
        # In a star, several leaves have enough unmeasured neighbors to sample.
        graph = SimpleNamespace(n=6, edges=np.array([(0, node) for node in range(1, 6)]))
        expected = rubber_band.two_hop_pairs(graph, 1, 17)
        budget = Budget(self.model, 1., frac=1.)
        for exhaust in (True, False):
            with self.subTest(exhaust=exhaust):
                self.now = 0.
                real_rng = np.random.default_rng(17)
                rng = Mock(wraps=real_rng)

                def sample(*args, **kwargs):
                    if exhaust:
                        self.now = budget.deadline
                    return real_rng.choice(*args, **kwargs)

                rng.choice.side_effect = sample
                with patch.object(rubber_band.np.random, "default_rng", return_value=rng):
                    result = rubber_band.two_hop_pairs(graph, 1, 17, budget=budget)
                if exhaust:
                    rng.choice.assert_called_once()
                    self.assertIsNone(result)
                else:
                    np.testing.assert_array_equal(result, expected)

        self.now = budget.deadline
        with patch.object(rubber_band.sp, "coo_matrix") as assemble:
            self.assertIsNone(rubber_band.two_hop_pairs(graph, 1, 17, budget=budget))
        assemble.assert_not_called()

    def test_spread_cutoff_keeps_completed_harmonic_start(self):
        budget = Budget(self.model, 1., frac=1.)

        def slow_pairs(*_args, **_kwargs):
            self.now = budget.deadline
            return np.array([0]), np.array([2])

        with (
            patch.object(rubber_band, "harmonic_start", return_value=self.better),
            patch.object(rubber_band, "two_hop_pairs", side_effect=slow_pairs),
            patch.object(rubber_band, "SpreadModel") as build,
            patch.object(rubber_band, "weighted_lm") as lm,
        ):
            x = rubber_band.spread_rubber_band_start(self.param, budget)
        np.testing.assert_array_equal(x, self.better)
        build.assert_not_called()
        lm.assert_not_called()

    def test_late_initialization_leaves_only_actual_short_escape_time(self):
        for handoff in (3., 4.25):
            with self.subTest(handoff=handoff):
                self.now = 0.

                def slow_paths(*_args, **_kwargs):
                    self.now = handoff
                    return np.zeros((3, 3))

                def prepare(_planar, x, _score, cutoff, report, **_kwargs):
                    np.testing.assert_array_equal(x, self.start)
                    self.assertAlmostEqual(cutoff, 4.235)
                    report["lift_stop"] = "test stop"
                    return [], None

                with (
                    patch.object(hop_mds, "shortest_path", side_effect=slow_paths) as paths,
                    patch.object(short, "prepare_lift", side_effect=prepare) as lift,
                    patch.object(short, "lbfgsb") as polish,
                ):
                    x, budget = combined.run(self.param, 5.)
                paths.assert_called_once()
                polish.assert_not_called()
                np.testing.assert_array_equal(x, self.start)
                self.assertEqual(budget.deadline, 4.25)
                if handoff < budget.deadline:
                    lift.assert_called_once()
                    self.assertEqual(budget.best_tag, "init (fallback x0)")
                    self.assertAlmostEqual(budget.lifting_report["cap_s"], 1.25)
                else:
                    lift.assert_not_called()
                    self.assertEqual(budget.log, [])
                    self.assertEqual(budget.lifting_report["status"], "no-incumbent")

    def test_bb_pgd_publishes_on_time_score_after_gradient_overrun(self):
        budget = Budget(self.model, 1., frac=1.)
        gradient = self.model.gradient

        def slow_second_gradient(x):
            if not np.array_equal(x, self.start):
                self.now = budget.deadline
            return gradient(x)

        with (
            patch.object(self.model, "gradient", side_effect=slow_second_gradient),
            patch.object(self.model, "objective", wraps=self.model.objective) as objective,
        ):
            x = bb_pgd.bb_pgd(self.model, self.start, budget, offer_every=0)
        self.assertEqual(objective.call_count, 2)
        self.assertLess(budget.best_f, problem.objective(self.start, self.param))
        np.testing.assert_array_equal(budget.best_x, x)

    def test_standalone_optimizers_return_feasible_start_at_expiry(self):
        supplied = self.start + 2.
        expected = problem.project(supplied, self.param)
        for run in (weighted_lm.run_weighted_lm, gnc.run_gnc, bb_pgd.run_bb_pgd):
            with self.subTest(run=run.__name__), patch.object(Model, "objective") as objective:
                x = run(self.param, 0., x0=supplied)
            objective.assert_not_called()
            np.testing.assert_array_equal(x, expected)


if __name__ == "__main__":
    unittest.main()
