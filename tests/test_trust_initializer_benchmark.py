"""Check the comparison schedule and its CSV output without running timed trials."""

import csv
import io
from itertools import pairwise
import os
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from experiments.starts.team_integration import benchmark_initializer as bench
from experiments.pipelines.paths import COURSE, SOLVERS

sys.path.insert(0, str(COURSE))
from common import runner
import problem


class InitializerBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.limits = {"short": 5., "long": 20.}
        self.param = problem.load(COURSE / "public" / "A_1.npz")

    def test_plan_has_adjacent_matched_pairs_in_either_order(self):
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                plan = list(bench.trial_plan(self.limits, reverse=reverse))
                self.assertEqual(len(plan), 16)
                self.assertEqual({row["instance"] for row in plan}, set(bench.INSTANCES))
                pairs = list(pairwise(plan))[::2]
                self.assertEqual({(row["instance"], row["budget_s"]) for row, _ in pairs},
                                 {(name, limit) for name in bench.INSTANCES for limit in self.limits.values()})
                for first, second in pairs:
                    for field in ("instance", "run", "budget_s", "seed"):
                        self.assertEqual(first[field], second[field])
                    self.assertEqual((first["order"], second["order"]), (1, 2))
                    arms = ["trust", "reviewed"] if reverse else ["reviewed", "trust"]
                    self.assertEqual([first["arm"], second["arm"]], arms)

    def record_first_trial(self, mode):
        trial = next(bench.trial_plan(self.limits))
        output = io.StringIO()
        with patch.dict(os.environ), patch.object(sys, "path", list(sys.path)), patch("builtins.print"):
            bench.benchmark([trial], mode, output, {"git_commit": "test", "git_dirty": False})
        output.seek(0)
        return next(csv.DictReader(output))

    def test_course_mode_records_projected_score_and_raw_feasibility(self):
        x = self.param.x0.copy()
        x[self.param.free[0], 0] = 1.25
        result = dict(x=x, status="ok", time=1.25, peak_mem_mb=4., error="")
        with patch.object(runner, "run", return_value=result) as run:
            row = self.record_first_trial("course")
        run.assert_called_once_with(SOLVERS / "final/combined_solver.py", "problem",
                                    COURSE / "public" / "A_1.npz", 5., root=COURSE, seed=bench.SEED)
        self.assertEqual(row["status"], "ok")
        self.assertEqual(float(row["runtime_s"]), 1.25)
        self.assertEqual(row["feasible"], "False")
        self.assertEqual(float(row["violation"]), .25)
        self.assertEqual(float(row["objective"]), problem.objective(problem.project(x, self.param), self.param))

    def test_stage_mode_records_initialization_downstream_and_lifting_scores(self):
        budget = SimpleNamespace(
            initialization_method="masked-hop-mds", recipe_error=None,
            log=[(.5, "init", 10.), (.7, "warmup (squared)", 9.), (.8, "gnc mu=2", 6.),
                 (1., "gnc", 7.), (1.2, "polish lm", 5.), (1.4, "polish lbfgsb", 4.),
                 (1.5, "polish lbfgsb", float("inf")), (1.8, "lift recovery", 3.),
                 (1.9, "lift recovery", 2.5)],
            lifting_report={"status": "improved", "entry_s": 1.6, "incumbent_objective": 4.,
                            "retained_objective": 3., "second_attempt": {"status": "improved",
                                                                         "incumbent_objective": 3.,
                                                                         "retained_objective": 2.5}},
        )
        solver = Mock()
        solver.run.return_value = self.param.x0, budget
        with (
            patch.object(bench, "import_module", return_value=solver),
            patch.object(bench, "perf_counter", side_effect=[10., 12.]),
            patch.object(runner, "run") as run,
        ):
            row = self.record_first_trial("stages")
        run.assert_not_called()
        self.assertEqual(row["initialization_method"], "masked-hop-mds")
        expected = {"init_scored_s": .5, "init_objective": 10., "warmup_objective": 9., "gnc_objective": 7.,
                    "polish_lm_objective": 5., "polish_lbfgsb_objective": 4., "upstream_best_objective": 4.,
                    "lift1_gain_pct": 25., "lift2_gain_pct": 100 / 6., "runtime_s": 2.}
        for field, value in expected.items():
            self.assertAlmostEqual(float(row[field]), value)
        self.assertEqual(row["feasible"], "True")


if __name__ == "__main__":
    unittest.main()
