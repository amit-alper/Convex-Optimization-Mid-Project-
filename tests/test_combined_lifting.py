"""Synthetic integration checks for the short, long, and squared-loss routes."""

import sys
import unittest
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np

from experiments.pipelines.paths import COURSE, SOLVERS

sys.path.insert(0, str(COURSE))
sys.path.insert(0, str(SOLVERS))
import final.gnc_pipeline as gnc_v5
import final.lbfgsb_polish as upstream
import final.combined_solver as combined
import final.lifting as integrated
import final.short_lifting as short
import problem
from core import budget as clock_budget, pipeline
from optimizers import dimension_lifting as lift
from optimizers.height_recovery import PlanarModel


class CombinedLiftingTests(unittest.TestCase):
    def setUp(self):
        self.start = np.array([[0., 0.], [.6, 0.]])
        self.first = np.array([[0., 0.], [.4, 0.]])
        self.second = np.array([[0., 0.], [.2, 0.]])
        self.param = problem.Instance(
            dict(x0=self.start, edges=np.array([(0, 1)]), dist=np.array([.2]),
                 anchor=np.array([0]), anchor_pos=self.start[:1]),
            dict(kind="test", n=2, q=2, loss="huber", delta=.1),
        )
        self.now = 0.

    def fake_clock(self):
        stack = ExitStack()
        for module in (clock_budget, pipeline, integrated, lift):
            stack.enter_context(patch.object(module, "perf_counter", lambda: self.now))
        return stack

    def simulate_huber(self, limit, *, repeat_lift=True, late=False):
        initial_deadlines, starts, lift_deadlines, settings, polish_calls = [], [], [], [], []
        self.now = 0.

        def initialize(_model, budget):
            initial_deadlines.append(budget.deadline)
            return self.start

        def prepare(model, x, _score, deadline, _report, **kwargs):
            starts.append(x.copy())
            lift_deadlines.append(deadline)
            settings.append(kwargs)
            return [], lift.at_height(x, model.param.free, [.01])

        def optimize(model, x, budget, *, fused=False):
            polish_calls.append((isinstance(model, PlanarModel), fused, budget.deadline))
            if not isinstance(model, PlanarModel):
                self.now = 2.75 if limit == 5. else 4.
                return x
            point, self.now = (self.first, 8.) if len(starts) == 1 else (self.second, 10.)
            if limit == 5.:
                self.now = 3.25
            budget.offer(point, "candidate")
            return point

        def recover(model, lifted, budget, deadline, *, gradual, polish):
            self.assertTrue(gradual)
            self.assertAlmostEqual(deadline, budget.deadline)
            if limit == 5.:
                self.assertIs(polish, short.polish_planar)
            else:
                self.assertIsNone(polish)
            selected = optimize if polish is None else polish
            selected(model, lifted[:, :2], budget)
            return []

        violation = self.param.violation

        def validate(x):
            if late and np.array_equal(x, self.second):
                self.now = 17.
            return violation(x)

        with (
            self.fake_clock(),
            patch.object(upstream, "original_recipe",
                         side_effect=lambda _m, _t, *, final_polish: (initialize, [final_polish])),
            patch.object(short, "prepare_lift", prepare),
            patch.object(integrated, "prepare_lift", prepare),
            patch.object(integrated, "recover_planar", recover),
            patch.object(upstream, "lbfgsb", optimize),
            patch.object(short, "lbfgsb", optimize),
            patch.object(self.param, "violation", validate),
        ):
            result, budget = combined.run(self.param, limit, repeat_lift=repeat_lift)
        return result, budget, initial_deadlines, starts, lift_deadlines, settings, polish_calls

    def test_real_recipe_uses_explicit_polisher_with_renamed_default(self):
        calls = []

        def initialize(_model, _budget, _cfg):
            calls.append("initialize")
            return self.start

        def lm(_model, x, _weights, _budget, *, tag, **_kwargs):
            calls.append(tag)
            return x

        def gnc(_model, x, _budget, _cutoff, **_kwargs):
            calls.append("gnc")
            return x, None

        def pgd(_model, x, _budget, *, tag):
            calls.append(tag)
            return x

        def polish(_model, x, _budget, *, fused):
            self.assertTrue(fused)
            calls.append("polish lbfgsb")
            return x

        def finish(_model, _budget, report, *, polish):
            calls.append("short lift")
            report["status"] = "ran"

        with (
            self.fake_clock(),
            patch.object(gnc_v5, "BB_PGD_TAG", "renamed BB-PGD"),
            patch.object(gnc_v5, "choose_start", initialize),
            patch.object(gnc_v5, "weighted_lm", lm),
            patch.object(gnc_v5, "gnc", gnc),
            patch.object(gnc_v5, "bb_pgd", pgd),
            patch.object(short, "lbfgsb", polish),
            patch.object(short, "finish_short_lifting", finish),
        ):
            _, control = gnc_v5.run(self.param, 5.)
            expected_upstream = ["initialize", "warmup", "gnc", "polish lm"]
            self.assertEqual(calls, [*expected_upstream, "renamed BB-PGD"])
            self.assertIsNone(control.recipe_error)
            calls.clear()
            x, budget = combined.run(self.param, 5.)

        np.testing.assert_array_equal(x, self.start)
        self.assertEqual(calls, [*expected_upstream, "polish lbfgsb", "short lift"])
        self.assertEqual(budget.lifting_report["status"], "ran")
        self.assertIsNone(budget.recipe_error)
        self.assertNotIn("polish lbfgsb", [tag for _, tag, _ in budget.log])

    def test_recipe_and_wrapper_failures_expose_diagnostics(self):
        def fail(*_args, **_kwargs):
            raise ValueError("broken recipe")

        for build in ("recipe", "wrapper"):
            with self.subTest(build=build), self.fake_clock():
                if build == "recipe":
                    with patch.object(upstream, "original_recipe", side_effect=fail):
                        x, budget = combined.run(self.param, 5.)
                    self.assertEqual(budget.lifting_report["status"], "no-incumbent")
                    self.assertEqual(budget.deadline, 4.25)
                else:
                    x, budget = integrated.run(self.param, 20., wrap_recipe=fail)
                np.testing.assert_array_equal(x, problem.project(self.param.x0, self.param))
                self.assertEqual(budget.recipe_error, "ValueError: broken recipe")
                self.assertEqual(budget.log, [])

    def test_short_run_uses_reserved_allocation_and_one_fused_escape(self):
        x, budget, upstream_deadlines, starts, deadlines, settings, calls = self.simulate_huber(5.)
        np.testing.assert_array_equal(x, self.first)
        self.assertEqual(upstream_deadlines, [2.75])
        np.testing.assert_array_equal(starts, [self.start])
        np.testing.assert_allclose(deadlines, [4.235])
        self.assertEqual(settings, [{"curvature_cap_s": .10, "lift_share": .45}])
        self.assertEqual([call[:2] for call in calls], [(False, True), (True, True)])
        self.assertAlmostEqual(budget.deadline, 4.25)
        self.assertAlmostEqual(budget.lifting_report["cap_s"], 1.5)
        self.assertNotIn("second_attempt", budget.lifting_report)

    def test_long_run_uses_the_reviewed_caps_and_can_disable_the_repeat(self):
        for repeat_lift in (True, False):
            with self.subTest(repeat_lift=repeat_lift):
                x, budget, upstream_deadlines, starts, deadlines, settings, calls = self.simulate_huber(
                    20., repeat_lift=repeat_lift,
                )
                np.testing.assert_array_equal(x, self.second if repeat_lift else self.first)
                self.assertEqual(upstream_deadlines, [17.])
                np.testing.assert_array_equal(starts, [self.start, self.first] if repeat_lift else [self.start])
                np.testing.assert_allclose(deadlines, [13.985, 16.985] if repeat_lift else [13.985])
                self.assertEqual(settings, [{}] * len(starts))
                self.assertEqual([call[:2] for call in calls], [(False, False)] + [(True, False)] * len(starts))
                self.assertEqual(budget.deadline, 17.)
                self.assertEqual(budget.lifting_report["cap_s"], 10.)
                self.assertEqual(budget.lifting_report["status"], "improved")
                if repeat_lift:
                    self.assertEqual(budget.lifting_report["second_attempt"]["status"], "improved")
                else:
                    self.assertNotIn("second_attempt", budget.lifting_report)

    def test_late_second_validation_preserves_the_first_planar_incumbent(self):
        x, budget, *_ = self.simulate_huber(20., late=True)
        self.assertEqual(budget.lifting_report["status"], "improved")
        self.assertEqual(budget.lifting_report["second_attempt"]["status"], "validation-cutoff")
        np.testing.assert_array_equal(x, self.first)
        self.assertEqual(budget.best_f, problem.objective(self.first, self.param))

    def test_squared_loss_matches_unreserved_separate_polish_at_both_budgets(self):
        self.param.loss = "squared"
        deadlines = []

        def initialize(_model, _budget):
            return self.start

        def polish(_model, _x, budget):
            deadlines.append(budget.deadline)
            budget.offer(self.first, "separate polish")
            return self.first

        with (
            self.fake_clock(),
            patch.object(upstream, "original_recipe",
                         side_effect=lambda _m, _t, *, final_polish: (initialize, [final_polish])),
            patch.object(upstream, "lbfgsb", polish),
            patch.object(short, "lbfgsb") as fused,
            patch.object(short, "finish_short_lifting") as short_finish,
            patch.object(integrated, "finish_lifting") as long_finish,
        ):
            for limit in (5., 20.):
                with self.subTest(limit=limit):
                    expected = upstream.solver(self.param, limit)
                    actual = combined.solver(self.param, limit)
                    np.testing.assert_array_equal(actual, expected)
        fused.assert_not_called()
        short_finish.assert_not_called()
        long_finish.assert_not_called()
        self.assertEqual(deadlines, [4.25, 4.25, 17., 17.])


if __name__ == "__main__":
    unittest.main()
