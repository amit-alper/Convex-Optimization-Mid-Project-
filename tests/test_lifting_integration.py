"""Gating, time accounting, incumbent retention, and shared traces."""

import sys
import unittest
from unittest.mock import patch

import numpy as np

from experiments.pipelines.convergence_trace import Trace
from experiments.pipelines.paths import COURSE, SOLVERS

sys.path.insert(0, str(COURSE))
sys.path.insert(0, str(SOLVERS))
import final.lbfgsb_polish as gnc_v5_lbfgsb
import final.lifting as integrated
import problem
from core.budget import Budget
from core.derivatives import Model
from optimizers import dimension_lifting as lift


class LiftingIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.start = np.array([[0., 0.], [.6, 0.]])
        self.improved = np.array([[0., 0.], [.2, 0.]])
        self.param = problem.Instance(
            dict(x0=self.start, edges=np.array([(0, 1)]), dist=np.array([.2]),
                 anchor=np.array([0]), anchor_pos=self.start[:1]),
            dict(kind="test", n=2, q=2, loss="huber", delta=.1),
        )

    def make_budget(self):
        model = Model(self.param)
        budget = Budget(model, 20., t0=0.)
        budget.offer_scored(self.start, model.objective(self.start), "incumbent", evaluated_at=0.)
        return model, budget

    def test_policy_delegates_without_a_finisher(self):
        for loss, limit, enabled, status in (
            ("huber", 5., True, "short-budget"),
            ("squared", 20., True, "non-huber"),
            ("huber", 20., False, "disabled"),
        ):
            with self.subTest(status=status):
                self.param.loss = loss
                _, budget = self.make_budget()
                with patch.object(integrated, "run_lbfgsb", return_value=(self.start, budget)) as upstream:
                    x, report_budget = integrated.run(self.param, limit, lifting=enabled)
                self.assertIs(x, self.start)
                self.assertEqual(report_budget.lifting_report["status"], status)
                upstream.assert_called_once_with(self.param, limit, record=None, verbose=False, finish=None,
                                                 polish=None, wrap_recipe=None)

    def test_leftover_time_gate_and_both_deadline_caps(self):
        for entry, cap in ((4., 10.), (9., 8.), (15.5, None)):
            with self.subTest(entry=entry):
                model, budget = self.make_budget()
                report = {}
                lifted = lift.at_height(self.start, self.param.free, [.01])
                with (
                    patch.object(integrated, "perf_counter", return_value=entry),
                    patch.object(lift, "perf_counter", return_value=entry),
                    patch.object(integrated, "prepare_lift", return_value=([], lifted)) as prepare,
                    patch.object(integrated, "recover_planar", return_value=[]) as recover,
                ):
                    integrated.finish_lifting(model, budget, report)
                np.testing.assert_array_equal(budget.best_x, self.start)
                if cap is None:
                    self.assertEqual(report["status"], "insufficient-time")
                    prepare.assert_not_called()
                    recover.assert_not_called()
                else:
                    self.assertEqual(report["status"], "kept-incumbent")
                    self.assertEqual(report["cap_s"], cap)
                    self.assertAlmostEqual(prepare.call_args.args[3], entry + cap - integrated.FINAL_RESERVE_S)
                    self.assertEqual(recover.call_args.args[3], prepare.call_args.args[3])
                    self.assertTrue(recover.call_args.kwargs["gradual"])

    def test_late_validation_preserves_the_original_incumbent(self):
        now = 8.
        model, budget = self.make_budget()
        report = {}
        lifted = lift.at_height(self.start, self.param.free, [.01])
        violation = self.param.violation

        def recover(planar, _lifted, local, _deadline, *, gradual, polish=None):
            local.offer_scored(self.improved, planar.objective(self.improved), "recovered", evaluated_at=16.)
            return []

        def slow_check(x):
            nonlocal now
            now = 17.
            return violation(x)

        with (
            patch.object(integrated, "perf_counter", lambda: now),
            patch.object(lift, "perf_counter", lambda: now),
            patch.object(integrated, "prepare_lift", return_value=([], lifted)),
            patch.object(integrated, "recover_planar", recover),
            patch.object(self.param, "violation", slow_check),
        ):
            integrated.finish_lifting(model, budget, report)
        self.assertEqual(report["status"], "validation-cutoff")
        np.testing.assert_array_equal(budget.best_x, self.start)

    def test_no_curvature_mode_skips_recovery(self):
        model, budget = self.make_budget()
        report = {}

        def prepare(_model, _x, _score, _deadline, details):
            details["lift_stop"] = "no verified negative mode"
            return [], None

        with (
            patch.object(integrated, "perf_counter", return_value=4.),
            patch.object(lift, "perf_counter", return_value=4.),
            patch.object(integrated, "prepare_lift", prepare),
            patch.object(integrated, "recover_planar") as recover,
        ):
            integrated.finish_lifting(model, budget, report)
        recover.assert_not_called()
        self.assertEqual(report["status"], "no verified negative mode")
        np.testing.assert_array_equal(budget.best_x, self.start)

    def test_finalizer_uses_upstream_best_and_records_planar_improvement(self):
        worse = np.array([[0., 0.], [.9, 0.]])
        lifted = lift.at_height(self.start, self.param.free, [.01])
        trace = Trace("synthetic.npz")

        def recipe(_model, _time):
            return lambda _m, _b: self.start, [("polish lbfgsb", lambda _m, _x, _b: worse)]

        def recover(planar, _lifted, local, _deadline, *, gradual, polish=None):
            local.offer_scored(self.improved, planar.objective(self.improved), "recovered")
            return []

        with (
            patch.object(gnc_v5_lbfgsb, "recipe", recipe),
            patch.object(integrated, "prepare_lift", return_value=([], lifted)) as prepare,
            patch.object(integrated, "recover_planar", recover),
        ):
            x, budget = integrated.run(self.param, 20., record=trace.record)
        np.testing.assert_array_equal(prepare.call_args.args[1], self.start)
        np.testing.assert_array_equal(x, self.improved)
        np.testing.assert_array_equal(trace.positions[-1], self.improved)
        self.assertEqual(budget.lifting_report["status"], "improved")
        self.assertTrue(all(p.shape == self.start.shape for p in trace.positions))
        self.assertTrue(np.all(np.diff(trace.iterations) > 0))
        self.assertTrue(np.all(np.diff(trace.elapsed_s) >= 0))


if __name__ == "__main__":
    unittest.main()
