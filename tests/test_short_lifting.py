"""Small synthetic and mocked checks for the short escape and its matched benchmark."""

import csv
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.pipelines.paths import COURSE, SOLVERS

sys.path.insert(0, str(COURSE))
sys.path.insert(0, str(SOLVERS))
import final.lbfgsb_polish as gnc_v5_lbfgsb
import final.lifting as integrated
import final.short_lifting as short
import problem
from core import budget as budget_module, pipeline
from core.budget import Budget
from core.derivatives import Model
from experiments.lifting.short_lifting import benchmark as matched
from optimizers import dimension_lifting as lift, height_recovery as recovery


class ShortLiftingTests(unittest.TestCase):
    def setUp(self):
        self.now = 0.0
        self.start = np.array([[0., 0.], [.1, 0.]])
        self.improved = np.array([[0., 0.], [.4, 0.]])
        self.param = problem.Instance(
            dict(x0=self.start, edges=np.array([(0, 1)]), dist=np.array([.4]),
                 anchor=np.array([0]), anchor_pos=self.start[:1]),
            dict(kind="test", n=2, q=2, loss="huber", delta=.1),
        )

    def fake_clock(self):
        stack = ExitStack()
        for module in (budget_module, pipeline, integrated, lift, recovery, matched):
            stack.enter_context(patch.object(module, "perf_counter", lambda: self.now))
        return stack

    def upstream_budget(self):
        model = Model(self.param)
        budget = Budget(model, 5., t0=0.)
        budget.offer_scored(self.start, model.objective(self.start), "incumbent", evaluated_at=0.)
        return budget

    def test_short_entry_runs_reviewed_schedule_inside_reserved_window(self):
        limits = []
        smallest_modes = lift.smallest_modes

        def initialize(_model, budget):
            self.assertAlmostEqual(budget.deadline, 2.75)
            return self.start

        def upstream_step(_model, _x, budget):
            self.assertAlmostEqual(budget.deadline, 2.75)
            self.now = 2.75
            return np.zeros_like(self.start)

        def curvature(hessian, deadline):
            self.assertAlmostEqual(deadline, 2.85)
            self.now = 2.80
            return smallest_modes(hessian, deadline)

        def optimize(_model, seed, value, deadline, *, height_limit=None):
            limits.append(deadline)
            self.now = deadline - .005
            return seed, value, 1, "test cutoff"

        def polish(_model, x, budget):
            self.assertEqual(x.shape, self.start.shape)
            self.assertAlmostEqual(budget.deadline, 4.235)
            budget.offer(self.improved, "improved planar point")

        with (
            self.fake_clock(),
            patch.object(gnc_v5_lbfgsb, "recipe", return_value=(initialize, [("upstream", upstream_step)])),
            patch.object(lift, "smallest_modes", curvature),
            patch.object(lift, "optimize_lifted", optimize),
            patch.object(recovery, "optimize_lifted", optimize),
            patch.object(short, "polish_planar", polish),
        ):
            x, budget = short.run(self.param, 5.)

        np.testing.assert_array_equal(x, self.improved)
        self.assertAlmostEqual(budget.deadline, 4.25)
        self.assertEqual(self.param.violation(x), 0.)
        report = budget.lifting_report
        self.assertEqual(report["status"], "improved")
        self.assertEqual(report["verified_modes"], 1)
        self.assertAlmostEqual(report["cap_s"], 1.5)
        self.assertEqual([stage["stage"] for stage in report["recovery"]], ["h/2", "h/8", "zero"])
        lift_limit = 2.80 + .45 * (4.235 - 2.80)
        recovery_start = lift_limit - .005
        window = 4.235 - recovery_start
        np.testing.assert_allclose(limits, [lift_limit, recovery_start + .20 * window,
                                           recovery_start + .40 * window])

    def test_other_runs_use_the_unreserved_recipe(self):
        for max_time, loss, q in ((20., "huber", 2), (5., "squared", 2), (5., "huber", 3)):
            with self.subTest(max_time=max_time, loss=loss, q=q):
                self.param.loss, self.param.q = loss, q
                with patch.object(short, "run_lbfgsb", return_value=(self.start, None)) as ordinary:
                    x, _ = short.run(self.param, max_time)
                self.assertIs(x, self.start)
                ordinary.assert_called_once_with(self.param, max_time, record=None, verbose=False, polish=None,
                                                 wrap_recipe=None)

    def test_upstream_overrun_clips_escape_and_late_validation_keeps_incumbent(self):
        self.now = 3.0
        budget = self.upstream_budget()
        report = {}
        lifted = lift.at_height(self.start, self.param.free, [.01])
        violation = self.param.violation

        def finish(_model, _lifted, local, deadline, *, gradual, polish):
            self.assertAlmostEqual(deadline, 4.235)
            local.offer(self.improved, "candidate")
            return []

        def slow_validation(x):
            self.now = 4.25
            return violation(x)

        with (
            self.fake_clock(),
            patch.object(short, "prepare_lift", return_value=([], lifted)),
            patch.object(integrated, "recover_planar", finish),
            patch.object(self.param, "violation", slow_validation),
        ):
            short.finish_short_lifting(budget.model, budget, report)
        self.assertAlmostEqual(report["cap_s"], 1.25)
        self.assertEqual(report["status"], "validation-cutoff")
        np.testing.assert_array_equal(budget.best_x, self.start)

    def test_planar_adapter_can_offer_an_improvement_and_its_late_return_is_ignored(self):
        budget = self.upstream_budget()

        def convexify(_model, x, local):
            np.testing.assert_array_equal(x, self.start)
            self.assertAlmostEqual(local.deadline, 1.485)
            x[:] = self.improved
            local.offer(x, "first feasible point")
            self.now = local.deadline
            return np.zeros_like(x)

        with self.fake_clock():
            result, report, elapsed = matched.run_arm(budget, 1.5, "convexification", convexification=convexify)
        self.assertEqual(report["status"], "improved")
        self.assertLess(elapsed, 1.5)
        np.testing.assert_array_equal(result, self.improved)
        np.testing.assert_array_equal(budget.best_x, self.start)

    def test_infeasible_recovery_cannot_replace_the_incumbent(self):
        self.now = 2.75
        budget = self.upstream_budget()
        lifted = lift.at_height(self.start, self.param.free, [.01])
        infeasible = self.improved.copy()
        infeasible[0, 0] = .01

        def recover(_model, _lifted, local, _deadline, **_kwargs):
            local.offer_scored(infeasible, 0., "infeasible")
            return []

        report = {}
        with (
            self.fake_clock(),
            patch.object(short, "prepare_lift", return_value=([], lifted)),
            patch.object(integrated, "recover_planar", recover),
        ):
            short.finish_short_lifting(budget.model, budget, report)
        self.assertEqual(report["status"], "infeasible-recovery")
        np.testing.assert_array_equal(budget.best_x, self.start)

    def test_zero_escape_window_keeps_the_upstream_incumbent_in_every_arm(self):
        upstream = self.upstream_budget()
        self.now = upstream.deadline
        with (
            self.fake_clock(),
            patch.object(short, "prepare_lift") as lift,
            patch.object(matched, "ordinary") as ordinary,
            patch.object(upstream.model, "objective", wraps=upstream.model.objective) as score,
            patch.object(self.param, "objective", wraps=self.param.objective) as course_score,
        ):
            for method in matched.METHODS:
                with self.subTest(method=method):
                    x, report, elapsed = matched.run_arm(upstream, 0., method, convexification=ordinary)
                    np.testing.assert_array_equal(x, upstream.best_x)
                    self.assertFalse(np.shares_memory(x, upstream.best_x))
                    self.assertEqual(report["status"], "insufficient-time")
                    self.assertEqual(report["remaining_s"], 0.)
                    self.assertEqual(elapsed, 0.)
        lift.assert_not_called()
        ordinary.assert_not_called()
        score.assert_not_called()
        course_score.assert_not_called()

    def test_benchmark_archives_one_incumbent_and_one_cap_per_group(self):
        self.now = 3.0
        budget = self.upstream_budget()
        checkout = {"git_commit": "33d13e4", "git_dirty": False}
        with (
            self.fake_clock(),
            tempfile.TemporaryDirectory() as directory,
            patch.object(short, "run_upstream", return_value=(self.start, budget)) as capture,
            patch.object(matched, "run_arm", return_value=(self.start, {"status": "kept-incumbent"}, .1)) as arm,
            patch("builtins.print"),
        ):
            out = Path(directory) / "results"
            matched.benchmark([(Path("test.npz"), self.param)], 1, None, out, checkout)
            with (out / "trials.csv").open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            archives = {row["incumbent_file"] for row in rows}
            self.assertEqual(len(archives), 1)
            with np.load(out / archives.pop()) as saved:
                np.testing.assert_array_equal(saved["x"], self.start)
                self.assertAlmostEqual(float(saved["escape_budget_s"]), 1.25)
        capture.assert_called_once_with(self.param)
        self.assertEqual([row["method"] for row in rows], list(matched.METHODS))
        self.assertEqual([call.args for call in arm.call_args_list],
                         [(budget, 1.25, method) for method in matched.METHODS])


if __name__ == "__main__":
    unittest.main()
