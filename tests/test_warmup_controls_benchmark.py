"""Check matched work and preservation of the reviewed solver's lifting routes."""

from importlib import import_module
from itertools import groupby
import json
import sys
import unittest
from unittest.mock import patch

import numpy as np

from experiments.team_integration import benchmark_initializer as bench
from experiments.team_integration import benchmark_trust_early as early
from experiments.team_integration import benchmark_warmup_controls as fixed
from pipelines.paths import COURSE, SOLVERS

sys.path[:0] = [str(SOLVERS), str(COURSE)]
import gnc_v5
import gnc_v5_lbfgsb_repeated_lifting as repeated
import gnc_v5_lbfgsb_short_lifting as short
import problem
from core import budget as clock_budget
from core.derivatives import Model
from optimizers import lbfgsb


class WarmupControlsBenchmarkTests(unittest.TestCase):
    def test_six_matched_cases_use_the_archived_reviewed_ladders(self):
        limits = json.loads((COURSE / "package.json").read_text(encoding="utf-8"))["runs"]
        plan = list(bench.trial_plan(limits, instances=early.INSTANCES, arms=fixed.ARMS))
        self.assertEqual(len(plan), 18)
        with fixed.ARCHIVE.open(encoding="utf-8") as source:
            archived = {(row["instance"], row["run"]): row for row in map(json.loads, source) if row["arm"] == "reviewed"}
        for case, rows in groupby(plan, key=lambda row: (row["instance"], row["run"])):
            arms = list(rows)
            self.assertEqual([row["arm"] for row in arms], ["squared", "trusted_squared", "huber"])
            self.assertEqual({row["budget_s"] for row in arms}, {limits[case[1]]})
            row = archived[case]
            caps = fixed.archived_caps(row, inner_iters=3, final_iters=10)
            self.assertEqual(tuple(mu for mu, _ in caps.gnc_rounds[-2:]), (1., 1.))
            self.assertEqual(sum(cap for _, cap in caps.gnc_rounds),
                             sum(tag.startswith("gnc mu=") for _, tag, _ in row["budget_log"]))
            self.assertEqual(caps.planar_evaluations, {"short": 80, "long": 400}[case[1]])
            self.assertTrue(all(value > 0 for value in (caps.polish_lm_iters, caps.lift_evaluations,
                                                       caps.positive_height_evaluations)))

    def test_fixed_replay_preserves_start_objective_and_lift_opportunities(self):
        x0 = np.array([[0., 0.], [1., 0.], [.55, .35]])
        param = problem.Instance(
            dict(x0=x0, edges=np.array([(0, 1), (0, 2), (1, 2)]), dist=np.array([1., .7, .4]),
                 anchor=np.array([0, 1]), anchor_pos=x0[:2]),
            dict(kind="test", n=3, q=2, loss="huber", delta=.1),
        )
        schedule = ((8., 2), (2., 1), (1., 1), (1., 2))
        caps = fixed.WorkCaps(schedule, 2, 3, 4, 2)
        for limit, expected_attempts in ((5., [1]), (20., [1, 2])):
            for arm, module in fixed.ARMS:
                with self.subTest(limit=limit, arm=arm):
                    trace, attempts = early.StageGeometry(), []

                    def finish(model, budget, report, *, attempt=1, **_options):
                        attempts.append(attempt)
                        self.assertIs(model.param, param)
                        self.assertEqual(budget.deadline, .85 * limit)
                        report["status"] = "improved"

                    with (
                        patch.object(gnc_v5, "choose_start", return_value=x0),
                        patch.object(short, "finish_lifting", finish),
                        patch.object(repeated, "finish_lifting", finish),
                    ):
                        positions, budget, work = fixed.fixed_run(import_module(module), param, limit, caps, trace)
                    frames = {frame["stage"]: frame for frame in trace.frames}
                    np.testing.assert_array_equal(trace.positions[frames["init"]["positions_key"]], x0)
                    self.assertEqual([frame["mu"] for frame in trace.frames if "mu" in frame],
                                     [mu for mu, _ in schedule])
                    self.assertTrue(all(frame["scheduled_alpha"] == 0. for frame in trace.frames if "mu" in frame))
                    self.assertEqual([row["cap"] for row in work["lm"]], [5, 2, 1, 1, 2, 2])
                    self.assertEqual(attempts, expected_attempts)
                    self.assertEqual(budget.lifting_report["status"], "improved")
                    self.assertEqual(param.violation(positions), 0.)
                    self.assertAlmostEqual(budget.best_f, problem.objective(positions, param), places=15)

    def test_hard_evaluation_cap_preserves_the_best_scored_candidate(self):
        x0 = np.array([[0., 0.], [.6, 0.]])
        param = problem.Instance(
            dict(x0=x0, edges=np.array([(0, 1)]), dist=np.array([.2]), anchor=np.array([0]), anchor_pos=x0[:1]),
            dict(kind="test", n=2, q=2, loss="huber", delta=.1),
        )

        def line_search(evaluate, initial, **_options):
            for x in (initial, np.array([.3, 0.]), np.array([.2, 0.])):
                evaluate(x)
            self.fail("The third evaluation must hit the cap")

        calls = []
        model = Model(param)
        minimizer = fixed.capped_minimizer(line_search, 2, calls)
        with (
            patch.object(clock_budget, "perf_counter", lambda: 0.),
            patch.object(lbfgsb, "perf_counter", lambda: 0.),
        ):
            budget = clock_budget.Budget(model, 5.)
            result = lbfgsb.lbfgsb(model, x0, budget, minimizer=minimizer)
        np.testing.assert_array_equal(result, np.array([[0., 0.], [.3, 0.]]))
        np.testing.assert_array_equal(result, budget.best_x)
        self.assertEqual(budget.best_f, problem.objective(result, param))
        self.assertEqual(calls, [dict(evaluations=2, cap_reached=True)])


if __name__ == "__main__":
    unittest.main()
