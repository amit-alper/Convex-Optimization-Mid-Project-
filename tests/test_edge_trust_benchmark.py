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
        with (patch.object(matched, "lbfgsb", polish),
              patch.object(edge_trust_continuation, "lbfgsb", polish),
              patch.object(edge_trust_continuation, "edge_trust", trust),
              patch.object(matched.short, "prepare_lift", prepare),
              patch.object(matched.lifting, "prepare_lift", prepare),
              patch.object(matched.lifting, "recover_planar", recover),
              patch.object(self.param, "violation", validate)):
            for run, window in (("short", 1.25), ("long", 10.)):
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
                    self.assertGreaterEqual(elapsed, .0009)
                    self.assertEqual(budget.best_f, self.param.objective(self.better))
                    if method == "edge-trust":
                        self.assertAlmostEqual(elapsed, .033)
                        self.assertAlmostEqual(report["trust_s"], .03)
                    else:
                        self.assertAlmostEqual(elapsed, .001)
        self.assertEqual(len(lift_calls), 2)
        np.testing.assert_array_equal(incumbent[0], self.start)

    def test_benchmark_captures_once_per_group_and_archives_the_matched_starts(self):
        captures, arms = [], []
        before = self.param.objective(self.start)

        def capture(_param, run):
            self.now = 3. if run == "short" else 8.5
            budget = Budget(self.model, matched.LIMITS[run], t0=0., incumbent=(self.start, before))
            captures.append(run)
            return budget.best_x, budget

        def arm(model, incumbent, window, method, *, run):
            arms.append((incumbent, window, method, run))
            result = Budget(model, window, frac=1., incumbent=incumbent)
            return result, {"status": "kept-incumbent"}, .1

        with (tempfile.TemporaryDirectory() as directory,
              patch.object(matched.problem, "load", return_value=self.param),
              patch.object(matched, "capture_upstream", capture),
              patch.object(matched, "run_arm", arm),
              patch("builtins.print")):
            output = Path(directory) / "results"
            groups = matched.trial_groups(("B_1",), ("short", "long"), 1)
            matched.benchmark(groups, output, {"git_commit": "test", "git_dirty": False})
            with (output / "trials.csv").open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            with (output / "stages.jsonl").open(encoding="utf-8") as stream:
                stages = [json.loads(line) for line in stream]
            for run, window in (("short", 1.25), ("long", 8.5)):
                paired = [row for row in rows if row["run"] == run]
                self.assertEqual(len(paired), 3)
                self.assertEqual({float(row["escape_budget_s"]) for row in paired}, {window})
                self.assertEqual({float(row["objective"]) for row in paired}, {before})
                files = {row["positions_file"] for row in paired}
                self.assertEqual(len(files), 1)
                with np.load(output / files.pop(), allow_pickle=False) as positions:
                    for key in ("incumbent", *matched.METHODS):
                        np.testing.assert_array_equal(positions[key], self.start)
        self.assertEqual(captures, ["short", "long"])
        self.assertEqual(len(stages), 6)
        for group in (arms[:3], arms[3:]):
            self.assertEqual([call[2] for call in group], list(matched.METHODS))
            self.assertTrue(all(call[0] is group[0][0] and call[1] == group[0][1] for call in group))


if __name__ == "__main__":
    unittest.main()
