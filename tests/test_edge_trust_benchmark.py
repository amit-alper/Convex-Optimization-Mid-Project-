"""Check the matched experiment without running any timed public-instance trial."""

import csv
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from pipelines.paths import COURSE, SOLVERS

sys.path[:0] = [str(COURSE), str(SOLVERS)]
import problem
from core import budget as clock_budget
from core.budget import Budget
from core.derivatives import Model
from experiments.edge_trust_continuation import benchmark as matched
from optimizers import dimension_lifting, edge_trust_continuation


class EdgeTrustBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.start = np.array([[0., 0.], [.8, 0.]])
        self.better = np.array([[0., 0.], [.2, 0.]])
        self.param = problem.Instance(
            dict(x0=self.start, edges=np.array([(0, 1)]), dist=np.array([.2]),
                 anchor=np.array([0]), anchor_pos=self.start[:1]),
            dict(kind="test", n=2, q=2, loss="huber", delta=.1),
        )
        self.model = Model(self.param)
        self.now = 0.
        for module in (matched, clock_budget, matched.lifting, dimension_lifting, edge_trust_continuation):
            self.enterContext(patch.object(module, "perf_counter", lambda: self.now))

    def test_default_plan_covers_all_arms_with_rotating_order(self):
        stdout = StringIO()
        with (patch.object(sys, "argv", ["benchmark", "--plan"]),
              patch.object(matched, "capture_upstream") as capture,
              redirect_stdout(stdout)):
            matched.main()
        capture.assert_not_called()
        rows = list(csv.DictReader(StringIO(stdout.getvalue())))
        self.assertEqual(len(rows), 54)
        for name in ("B_1", "C_1", "D_1"):
            for run, limit, cap in (("short", 5., 1.5), ("long", 20., 10.)):
                group = [row for row in rows if row["instance"] == name and row["run"] == run]
                self.assertEqual({float(row["budget_s"]) for row in group}, {limit})
                self.assertEqual({float(row["escape_cap_s"]) for row in group}, {cap})
                self.assertEqual({row["fused"] for row in group}, {str(run == "short")})
                for method in matched.METHODS:
                    self.assertEqual({row["order"] for row in group if row["method"] == method}, {"1", "2", "3"})

    def test_arm_setup_and_validation_share_the_clock_and_planar_evaluator(self):
        polished = []
        lift_calls = []
        incumbent = (self.start, self.param.objective(self.start))

        def allocate(*args, **kwargs):
            budget = Budget(*args, **kwargs)
            self.now += .01
            return budget

        def dispatch(_seed):
            self.now += .02

        def polish(model, x, budget, *, fused):
            polished.append((budget.deadline, x.copy(), fused))
            if model.param is self.param:
                budget.offer(self.better, "test improvement")

        def prepare(_model, x, _score, deadline, _report, **options):
            lift_calls.append((x.copy(), deadline, options))
            return [], dimension_lifting.at_height(x, self.param.free, [.01])

        def recover(model, lifted, budget, _deadline, *, gradual, polish):
            polish(model, lifted[:, :2], budget)
            return []

        def trust(_param):
            self.now += .03
            return np.ones(1)

        def validate(x):
            self.now += .001
            return original_violation(x)

        original_violation = self.param.violation
        with (patch.object(matched, "Budget", side_effect=allocate),
              patch.object(matched.np.random, "seed", side_effect=dispatch),
              patch.object(matched, "lbfgsb", polish),
              patch.object(edge_trust_continuation, "lbfgsb", polish),
              patch.object(edge_trust_continuation, "edge_trust", trust),
              patch.object(matched.short, "prepare_lift", prepare),
              patch.object(matched.lifting, "prepare_lift", prepare),
              patch.object(matched.lifting, "recover_planar", recover),
              patch.object(self.param, "violation", validate)):
            for run, window in (("short", 1.25), ("long", 2.), ("long", 2.005), ("long", 10.)):
                polished.clear()
                for method in matched.METHODS:
                    self.now = 10.
                    first = len(polished)
                    budget, report, elapsed = matched.run_arm(self.model, incumbent, window, method, run=run)
                    used = polished[first:]
                    self.assertEqual(report["status"], "improved")
                    self.assertTrue(used)
                    np.testing.assert_array_equal(used[0][1], self.start)
                    self.assertEqual({fused for _, _, fused in used}, {run == "short"})
                    self.assertAlmostEqual(budget.deadline, 10. + window)
                    self.assertEqual(budget.best_f, self.param.objective(self.better))
                    if method == "edge-trust":
                        expected = [10. + fraction * window - matched.FINAL_RESERVE_S
                                    for _, fraction in edge_trust_continuation.SCHEDULE]
                        np.testing.assert_allclose([cutoff for cutoff, _, _ in used], expected, rtol=0., atol=1e-12)
                        self.assertAlmostEqual(elapsed, .063)
                        self.assertAlmostEqual(report["trust_s"], .03)
                    else:
                        self.assertAlmostEqual(used[0][0], budget.deadline - matched.FINAL_RESERVE_S)
                        self.assertAlmostEqual(elapsed, .031)
        self.assertEqual(len(lift_calls), 4)
        np.testing.assert_array_equal(incumbent[0], self.start)

    def test_ineligible_group_or_expired_dispatch_starts_no_escape(self):
        incumbent = (self.start, self.param.objective(self.start))

        def dispatch(_seed):
            self.now += 2.

        with (patch.object(matched.np.random, "seed", side_effect=dispatch) as reseed,
              patch.object(matched.lifting, "finish_planar_escape") as finish,
              patch.object(matched.lifting, "finish_lifting") as lift,
              patch.object(matched, "edge_trust_continuation") as trust):
            for window, eligible, runtime, status in ((1.995, False, 0., "insufficient-time"),
                                                      (2., True, 2., "setup-cutoff")):
                for method in matched.METHODS:
                    with self.subTest(window=window, method=method):
                        self.now = 10.
                        budget, report, elapsed = matched.run_arm(self.model, incumbent, window, method,
                                                                  run="long", eligible=eligible)
                        self.assertEqual(budget.deadline, 10. + window)
                        self.assertEqual(elapsed, runtime)
                        self.assertEqual(report["status"], status)
                        np.testing.assert_array_equal(budget.best_x, self.start)
        self.assertEqual(reseed.call_count, len(matched.METHODS))
        finish.assert_not_called()
        lift.assert_not_called()
        trust.assert_not_called()

    def test_benchmark_captures_once_per_group_and_archives_the_matched_starts(self):
        captures, arms = [], []
        before = self.param.objective(self.start)
        windows = iter((1.25, 1.995, 2., 2.005))

        def capture(_param, run):
            budget = Budget(self.model, matched.LIMITS[run], t0=0., incumbent=(self.start, before))
            self.now = budget.deadline - next(windows)
            captures.append(run)
            return budget.best_x, budget

        def arm(model, incumbent, window, method, *, run, eligible, seed):
            arms.append((incumbent, window, method, run, eligible, seed))
            result = Budget(model, window, frac=1., incumbent=incumbent)
            self.now += .02
            return result, {"status": "kept-incumbent" if eligible else "insufficient-time"}, .02

        groups = [*matched.trial_groups(("B_1",), ("short",), 1), *matched.trial_groups(("B_1",), ("long",), 3)]
        with (tempfile.TemporaryDirectory() as directory,
              patch.object(matched.problem, "load", return_value=self.param),
              patch.object(matched, "capture_upstream", capture),
              patch.object(matched, "run_arm", arm),
              patch("builtins.print")):
            output = Path(directory) / "results"
            matched.benchmark(groups, output, {"git_commit": "test", "git_dirty": False})
            with (output / "trials.csv").open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            with (output / "stages.jsonl").open(encoding="utf-8") as stream:
                stages = [json.loads(line) for line in stream]
            cases = (("short", 1, 1.25, True), ("long", 1, 1.995, False),
                     ("long", 2, 2., True), ("long", 3, 2.005, True))
            for run, repeat, window, eligible in cases:
                paired = [row for row in rows if row["run"] == run and int(row["repeat"]) == repeat]
                self.assertEqual(len(paired), 3)
                np.testing.assert_allclose([float(row["escape_budget_s"]) for row in paired], window)
                self.assertEqual({row["eligible"] for row in paired}, {str(eligible)})
                self.assertEqual({row["status"] for row in paired},
                                 {"kept-incumbent" if eligible else "insufficient-time"})
                self.assertEqual({float(row["objective"]) for row in paired}, {before})
                files = {row["positions_file"] for row in paired}
                self.assertEqual(len(files), 1)
                with np.load(output / files.pop(), allow_pickle=False) as positions:
                    for key in ("incumbent", *matched.METHODS):
                        np.testing.assert_array_equal(positions[key], self.start)
        self.assertEqual(captures, ["short", "long", "long", "long"])
        self.assertEqual(len(stages), 12)
        for index, ((_, methods), (_, _, _, eligible)) in enumerate(zip(groups, cases, strict=True)):
            group = arms[index * 3:(index + 1) * 3]
            self.assertEqual([call[2] for call in group], list(methods))
            self.assertEqual({call[4] for call in group}, {eligible})
            self.assertTrue(all(call[0] is group[0][0] and call[1] == group[0][1] for call in group))


if __name__ == "__main__":
    unittest.main()
