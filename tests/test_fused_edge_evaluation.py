"""Numerical and deadline regressions for the opt-in planar evaluation."""

import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Event
import unittest
from unittest.mock import patch

import numpy as np

from experiments.pipelines.paths import COURSE, SOLVERS

sys.path.insert(0, str(COURSE))
sys.path.insert(0, str(SOLVERS))
import problem
import final.lbfgsb_polish as upstream
import final.lifting as integrated
import final.short_lifting as short
from core import budget as budget_module
from core.budget import Budget
from core.derivatives import Model
from core.weighted import WeightedModel
from experiments.polish.fused_edge_evaluation import fused_solver
from experiments.lifting.short_lifting import benchmark as matched
from initialization.baseline_initialization import mds_start
from optimizers import lbfgsb as optimizer
from optimizers.dimension_lifting import at_height
from optimizers.height_recovery import PlanarModel


class FusedEdgeTests(unittest.TestCase):
    def test_paired_scores_and_gradients_with_anchors_duplicates_and_zero_length(self):
        x = np.array([[.25, .25], [.50, .25], [.50, .25], [.75, .24], [.10, .70]])
        edges = np.array([(1, 0), (0, 1), (1, 2), (1, 1), (2, 3), (4, 1), (4, 3), (4, 0)])
        for loss in ("squared", "huber"):
            param = problem.Instance(
                dict(x0=x, edges=edges, dist=np.array([.4, .1, .2, 0., .4, .45, .2, .45]),
                     anchor=np.array([0, 4]), anchor_pos=x[[0, 4]]),
                dict(kind="test", n=len(x), q=2, loss=loss, delta=.15),
            )
            weights = np.array([2., .25, 0., .5, .8, 1., 1.5, .1])
            for model in (Model(param), PlanarModel(param), WeightedModel(param, weights)):
                with self.subTest(loss=loss, model=type(model).__name__):
                    def check(function, initial, **_):
                        value, gradient = function(initial)
                        self.assertEqual(value, model.objective(x))
                        np.testing.assert_array_equal(gradient, model.to_vector(model.gradient(x)))

                    with patch.object(optimizer, "minimize", check):
                        result = optimizer.lbfgsb(model, x, Budget(model, 2.), fused=True)
                    np.testing.assert_array_equal(result, x)

    def test_fused_line_search_computes_geometry_once(self):
        param = problem.load(COURSE / "public" / "C_1.npz")
        model = PlanarModel(param)
        x = problem.project(param.x0, param)

        def evaluate_once(function, initial, **_):
            function(initial)

        with (
            patch.object(optimizer, "minimize", evaluate_once),
            patch.object(model, "edge_geometry", wraps=model.edge_geometry) as geometry,
            patch.object(model, "objective", side_effect=AssertionError("duplicated objective geometry")),
            patch.object(model, "gradient", side_effect=AssertionError("duplicated gradient geometry")),
        ):
            budget = Budget(model, 2.)
            optimizer.lbfgsb(model, x, budget, fused=True)
        geometry.assert_called_once()
        self.assertEqual(budget.best_f, problem.objective(x, param))

    def test_fused_gradient_overrun_keeps_the_score_that_finished_in_time(self):
        param = problem.load(COURSE / "public" / "A_1.npz")
        model = Model(param)
        x = problem.project(param.x0, param)
        better = mds_start(param)
        gradient = model.gradient_from_edge_terms
        now = 0.

        def delayed_gradient(*args):
            nonlocal now
            now += .025 if now >= .030 else .001
            return gradient(*args)

        def evaluate(function, initial, **_):
            nonlocal now
            function(initial)
            now = .030
            function(model.to_vector(better))
            self.fail("The gradient overrun must stop the line search")

        with (
            patch.object(budget_module, "perf_counter", lambda: now),
            patch.object(optimizer, "perf_counter", lambda: now),
            patch.object(optimizer, "minimize", evaluate),
            patch.object(model, "gradient_from_edge_terms", delayed_gradient),
        ):
            budget = Budget(model, .050, frac=1.)
            result = optimizer.lbfgsb(model, x, budget, fused=True)
        np.testing.assert_array_equal(result, better)
        np.testing.assert_array_equal(budget.best_x, better)
        self.assertAlmostEqual(budget.log[-1][0], .030)

    def test_fused_score_completed_after_cutoff_is_discarded(self):
        param = problem.load(COURSE / "public" / "A_1.npz")
        model = PlanarModel(param)
        x = problem.project(param.x0, param)
        better = mds_start(param)
        loss = model.loss_from_residuals
        now = 0.

        def delayed_loss(r):
            nonlocal now
            if now >= .030:
                now = .051
            return loss(r)

        def evaluate(function, initial, **_):
            nonlocal now
            function(initial)
            now = .030
            function(model.to_vector(better))
            self.fail("The late score must stop the line search")

        with (
            patch.object(budget_module, "perf_counter", lambda: now),
            patch.object(optimizer, "perf_counter", lambda: now),
            patch.object(optimizer, "minimize", evaluate),
            patch.object(model, "loss_from_residuals", delayed_loss),
            patch.object(model, "gradient_from_edge_terms", wraps=model.gradient_from_edge_terms) as gradient,
        ):
            budget = Budget(model, .050, frac=1.)
            result = optimizer.lbfgsb(model, x, budget, fused=True)
        gradient.assert_called_once()
        np.testing.assert_array_equal(result, x)
        self.assertEqual(budget.best_f, problem.objective(x, param))


class WeightedFusedEdgeTests(unittest.TestCase):
    def setUp(self):
        self.now = 0.
        for module in (budget_module, optimizer):
            self.enterContext(patch.object(module, "perf_counter", lambda: self.now))

    @staticmethod
    def model(loss):
        x = np.array([[.1, .1], [.3, .7], [.65, .35], [.9, .75]])
        param = problem.Instance(
            dict(x0=x, edges=np.array([(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]),
                 dist=np.array([.48, .58, .95, .2, .7, .3]), anchor=np.array([0, 3]), anchor_pos=x[[0, 3]]),
            dict(kind="test", n=len(x), q=2, loss=loss, delta=.125),
        )
        return WeightedModel(param, [.25, 2., .5, 1.25, .8, 0.])

    def test_weighted_evaluations_match_finite_differences(self):
        for loss in ("squared", "huber"):
            with self.subTest(loss=loss):
                model = self.model(loss)
                x = model.param.x0
                initial = model.to_vector(x)

                def reference(vector):
                    residuals = model.param.residuals(model.to_positions(vector, x))
                    losses = problem.huber(residuals, model.delta) if model.huber else .5 * residuals * residuals
                    return float(np.mean(model.edge_weights * losses))

                step = 1e-6
                differences = [(reference(initial + dx) - reference(initial - dx)) / (2 * step)
                               for dx in step * np.eye(initial.size)]
                evaluations = []

                def evaluate_once(function, vector, **_):
                    evaluations.append(function(vector))

                for fused in (False, True):
                    budget = Budget(model, 1.)
                    with (
                        patch.object(model, "edge_geometry", wraps=model.edge_geometry) as geometry,
                        patch.object(model, "residuals", wraps=model.residuals) as residuals,
                    ):
                        optimizer.lbfgsb(model, x, budget, fused=fused, minimizer=evaluate_once)
                    geometry.assert_called_once()
                    self.assertEqual(residuals.call_count, 0 if fused else 1)
                    self.assertEqual(budget.best_f, reference(initial))

                (separate_value, separate_gradient), (fused_value, fused_gradient) = evaluations
                self.assertEqual(fused_value, separate_value)
                np.testing.assert_array_equal(fused_gradient, separate_gradient)
                np.testing.assert_allclose(fused_gradient, differences, rtol=1e-7, atol=1e-9)

    def test_weighted_optimizer_trajectories_match_at_fixed_work(self):
        for loss in ("squared", "huber"):
            with self.subTest(loss=loss):
                model = self.model(loss)
                x = model.param.x0

                def run(fused):
                    points, scores, gradients, iterates = [], [], [], []

                    def traced_minimize(evaluate, initial, *, callback, options, **kwargs):
                        def evaluate_and_record(vector):
                            value, gradient = evaluate(vector)
                            points.append(vector.copy())
                            scores.append(value)
                            gradients.append(gradient.copy())
                            return value, gradient

                        def record_iteration(vector):
                            iterates.append(vector.copy())
                            return callback(vector)

                        return optimizer.minimize(evaluate_and_record, initial, callback=record_iteration,
                                                  options={**options, "maxiter": 8}, **kwargs)

                    budget = Budget(model, 1.)
                    result = optimizer.lbfgsb(model, x, budget, fused=fused, minimizer=traced_minimize)
                    self.assertGreater(len(iterates), 1)
                    self.assertEqual(model.param.violation(result), 0.)
                    self.assertLess(budget.best_f, model.objective(x))
                    self.assertEqual(budget.best_f, model.objective(result))
                    self.assertEqual(budget.log[-1][2], budget.best_f)
                    np.testing.assert_array_equal(result, budget.best_x)
                    return (points, scores, gradients, iterates, result), budget.log

                separate, separate_log = run(False)
                fused, fused_log = run(True)
                for actual, expected in zip(fused, separate, strict=True):
                    np.testing.assert_array_equal(actual, expected)
                self.assertEqual(fused_log, separate_log)

    def test_weighted_incumbent_uses_the_on_time_weighted_score(self):
        start = np.array([[0., .5], [1., .5], [.5, .5]])
        better = start.copy()
        better[2, 0] = .25
        for loss in ("squared", "huber"):
            param = problem.Instance(
                dict(x0=start, edges=np.array([(0, 2), (1, 2)]), dist=np.full(2, .25),
                     anchor=np.array([0, 1]), anchor_pos=start[:2]),
                dict(kind="test", n=3, q=2, loss=loss, delta=.125),
            )
            model = WeightedModel(param, [1., .125])
            self.assertGreater(problem.objective(better, param), problem.objective(start, param))
            self.assertLess(model.objective(better), model.objective(start))

            def delayed_gradient(*args):
                self.now += .025 if self.now >= .030 else .001
                return gradient(*args)

            def evaluate(function, initial, **_):
                function(initial)
                self.now = .030
                function(model.to_vector(better))
                self.fail("The gradient overrun must stop the line search")

            for fused in (False, True):
                with self.subTest(loss=loss, fused=fused):
                    self.now = 0.
                    budget = Budget(model, .050, frac=1.)
                    budget.offer(start, "incumbent")
                    gradient_method = "gradient_from_edge_terms" if fused else "gradient"
                    gradient = getattr(model, gradient_method)
                    with patch.object(model, gradient_method, delayed_gradient):
                        result = optimizer.lbfgsb(model, start, budget, fused=fused, minimizer=evaluate)
                    self.assertGreater(self.now, budget.deadline)
                    self.assertEqual(budget.best_tag, "polish lbfgsb")
                    self.assertEqual(budget.best_f, model.objective(better))
                    self.assertEqual(budget.log[-1], (.030, budget.best_tag, budget.best_f))
                    np.testing.assert_array_equal(result, better)
                    np.testing.assert_array_equal(budget.best_x, better)


class EvaluatorScopeTests(unittest.TestCase):
    def setUp(self):
        self.separate = []
        self.evaluated = []
        self.on_initialize = {}
        self.failing_recovery = None
        gradient = Model.gradient
        edge_gradient = Model.gradient_from_edge_terms

        def recipe(_model, _limit, *, final_polish):
            def initialize(model, _budget):
                hook = self.on_initialize.get(model.param.kind)
                if hook is not None:
                    hook()
                return model.param.x0

            return initialize, [final_polish]

        def prepare(model, incumbent, *_, **_kwargs):
            return [], at_height(incumbent, model.param.free, 0.)

        def minimize(evaluate, initial, **_):
            evaluate(initial)
            evaluate(initial - [.2, 0.])

        def separate(model, x):
            self.separate.append(self.stage(model))
            return gradient(model, x)

        def from_edges(model, r, u):
            name, stage = self.stage(model)
            self.evaluated.append((name, stage))
            if name == self.failing_recovery and stage == "recovery":
                raise RuntimeError("recovery evaluation failed")
            return edge_gradient(model, r, u)

        self.enterContext(patch.object(upstream, "original_recipe", recipe))
        self.enterContext(patch.object(integrated, "prepare_lift", prepare))
        self.enterContext(patch.object(short, "prepare_lift", prepare))
        self.enterContext(patch.object(optimizer, "minimize", minimize))
        self.enterContext(patch.object(Model, "gradient", separate))
        self.enterContext(patch.object(Model, "gradient_from_edge_terms", from_edges))

    @staticmethod
    def instance(name):
        x = np.array([[0., 0.], [.6, 0.]])
        return problem.Instance(
            dict(x0=x, edges=np.array([(0, 1)]), dist=np.array([.2]), anchor=np.array([0]), anchor_pos=x[:1]),
            dict(kind=name, n=len(x), q=2, loss="huber", delta=.1),
        )

    @staticmethod
    def stage(model):
        return model.param.kind, "recovery" if isinstance(model, PlanarModel) else "initial"

    def assert_evaluator(self, name, *, fused):
        actual = [stage for run, stage in self.evaluated if run == name]
        separate = [stage for run, stage in self.separate if run == name]
        self.assertEqual(actual, ["initial", "initial", "recovery", "recovery"])
        self.assertEqual(separate, [] if fused else actual)

    def test_overlapping_baseline_and_fused_calls_keep_their_own_evaluators(self):
        entered, release = Event(), Event()
        control = integrated.solver(self.instance("control"), 20.)

        def pause():
            entered.set()
            if not release.wait(5.):
                raise TimeoutError("overlapping baseline did not finish")

        self.on_initialize["fused"] = pause
        with ThreadPoolExecutor(max_workers=1) as worker:
            future = worker.submit(fused_solver.solver, self.instance("fused"), 20.)
            try:
                self.assertTrue(entered.wait(5.))
                baseline = integrated.solver(self.instance("overlap"), 20.)
            finally:
                release.set()
            fused = future.result(timeout=5.)
        self.assert_evaluator("overlap", fused=False)
        self.assert_evaluator("fused", fused=True)
        np.testing.assert_array_equal(baseline, control)
        np.testing.assert_array_equal(fused, control)

    def test_nested_calls_keep_each_selection_through_planar_recovery(self):
        nested = {}
        self.on_initialize["outer"] = lambda: nested.update(
            baseline=integrated.solver(self.instance("middle"), 20.))
        self.on_initialize["middle"] = lambda: nested.update(
            fused=fused_solver.solver(self.instance("inner"), 20.))

        outer = fused_solver.solver(self.instance("outer"), 20.)
        self.assert_evaluator("outer", fused=True)
        self.assert_evaluator("middle", fused=False)
        self.assert_evaluator("inner", fused=True)
        np.testing.assert_array_equal(nested["baseline"], outer)
        np.testing.assert_array_equal(nested["fused"], outer)

    def test_fused_recovery_exception_retains_incumbent_and_leaves_baseline_unchanged(self):
        control = integrated.solver(self.instance("control"), 20.)
        self.failing_recovery = "failure"
        fused = fused_solver.solver(self.instance("failure"), 20.)
        baseline = integrated.solver(self.instance("after"), 20.)

        self.assertEqual([stage for name, stage in self.evaluated if name == "failure"],
                         ["initial", "initial", "recovery"])
        self.assertFalse(any(name == "failure" for name, _ in self.separate))
        self.assert_evaluator("after", fused=False)
        np.testing.assert_allclose(fused, [[0., 0.], [.4, 0.]], atol=1e-15, rtol=0.)
        np.testing.assert_allclose(control, [[0., 0.], [.2, 0.]], atol=1e-15, rtol=0.)
        np.testing.assert_array_equal(baseline, control)

    def test_short_uses_fused_evaluation_in_both_phases_and_keeps_its_override_local(self):
        nested = {}
        self.on_initialize["short"] = lambda: nested.update(
            separate=short.run(self.instance("separate"), 5., polish=optimizer.lbfgsb)[0],
            long=integrated.solver(self.instance("long"), 20.))

        result = short.solver(self.instance("short"), 5.)

        self.assert_evaluator("short", fused=True)
        self.assert_evaluator("separate", fused=False)
        self.assert_evaluator("long", fused=False)
        np.testing.assert_array_equal(result, nested["separate"])
        np.testing.assert_array_equal(result, nested["long"])

    def test_matched_ordinary_uses_fused_evaluation(self):
        param = self.instance("ordinary")
        _, budget = short.run_upstream(param)

        result, report, _ = matched.run_arm(budget, short.ESCAPE_BUDGET_S, "lbfgsb", convexification=None)

        self.assert_evaluator("ordinary", fused=True)
        self.assertEqual(report["status"], "improved")
        self.assertEqual(param.violation(result), 0.)


if __name__ == "__main__":
    unittest.main()
