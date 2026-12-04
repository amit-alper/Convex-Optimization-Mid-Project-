"""Check matched work and preservation of the reviewed solver's lifting routes."""

from collections import Counter
from importlib import import_module
from itertools import groupby
import json
import sys
import unittest
from unittest.mock import Mock, patch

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
from core.weights import w_squared
from initialization import rubber_band
from optimizers import lbfgsb, weighted_lm as lm


def single_sensor():
    x0 = np.array([[0., 0.], [.6, 0.]])
    return problem.Instance(
        dict(x0=x0, edges=np.array([(0, 1)]), dist=np.array([.2]), anchor=np.array([0]), anchor_pos=x0[:1]),
        dict(kind="test", n=2, q=2, loss="huber", delta=.1),
    )


class WarmupControlsBenchmarkTests(unittest.TestCase):
    def test_each_arm_occupies_every_position_once_per_instance_and_budget(self):
        limits = json.loads((COURSE / "package.json").read_text(encoding="utf-8"))["runs"]
        positions = {(instance, run, arm, position) for instance in early.INSTANCES for run in limits
                     for arm, _ in fixed.ARMS for position in (1, 2, 3)}
        for reverse in (False, True):
            plan = list(fixed.trial_plan(limits, reverse=reverse))
            self.assertEqual(len(plan), 54)
            self.assertEqual(Counter((row["instance"], row["run"], row["arm"], row["order"]) for row in plan),
                             dict.fromkeys(positions, 1))
            blocks = groupby(plan, key=lambda row: (row["repeat"], row["instance"], row["run"]))
            seen = set()
            for (repeat, instance, run), rows in blocks:
                with self.subTest(repeat=repeat, instance=instance, run=run, reverse=reverse):
                    arms = list(rows)
                    seen.add((repeat, instance, run))
                    self.assertEqual([row["order"] for row in arms], [1, 2, 3])
                    self.assertCountEqual([(row["arm"], row["solver"]) for row in arms], fixed.ARMS)
                    self.assertEqual({row["budget_s"] for row in arms}, {limits[run]})
                    self.assertEqual({row["seed"] for row in arms}, {bench.SEED})
            self.assertEqual(seen, {(repeat, instance, run) for repeat in (1, 2, 3)
                                    for instance in early.INSTANCES for run in limits})

    def test_six_matched_cases_use_archived_ladders_and_attempt_allowances(self):
        with fixed.ARCHIVE.open(encoding="utf-8") as source:
            archived = [row for row in map(json.loads, source)
                        if row["arm"] == "reviewed" and row["instance"] in early.INSTANCES]
        self.assertEqual(len(archived), 6)
        for row in archived:
            caps = fixed.archived_caps(row, warmup_iters=5, inner_iters=3, final_iters=10)
            self.assertEqual(tuple(mu for mu, _ in caps.gnc_rounds[-2:]), (1., 1.))
            gnc_iters = sum(tag.startswith("gnc mu=") for _, tag, _ in row["budget_log"])
            self.assertEqual(sum(cap for _, cap in caps.gnc_rounds), gnc_iters)
            self.assertEqual(caps.lm_linear_solves, 4 * (30 + 5 + gnc_iters + caps.polish_lm_iters))
            self.assertEqual(caps.planar_evaluations, {"short": 80, "long": 400}[row["run"]])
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
        caps = fixed.WorkCaps(gnc_rounds=schedule, polish_lm_iters=2, lm_linear_solves=100,
                              planar_evaluations=3, lift_evaluations=4, positive_height_evaluations=2)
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

    def test_lm_counts_failed_and_rejected_solves_across_calls_and_accepts_the_last_step(self):
        param = single_sensor()
        model = Model(param)
        work = []
        local = fixed.capped_lm(2, 4, work)
        solve = Mock(side_effect=[np.array([-.1, 0.]), np.full(2, np.nan), np.zeros(2), np.array([-.2, 0.]),
                                  AssertionError("attempted more than four linear solves")])
        with patch.dict(lm.LINEAR_SOLVERS, cg=solve), patch.object(clock_budget, "perf_counter", lambda: 0.):
            budget = clock_budget.Budget(model, 5.)
            start = local(model, param.x0, w_squared(), budget, max_iters=1, linear="cg", tag="warmup")
            polished = local(model, start, w_squared(), budget.share(.6), max_iters=2, linear="cg", tag="gnc mu=1")
            result = local(model, polished, w_squared(), budget, max_iters=10, linear="cg", tag="polish lm")

        self.assertEqual(solve.call_count, 4)
        np.testing.assert_allclose([call.args[2] for call in solve.call_args_list], [.001, .001, .004, .016])
        self.assertEqual([call["linear_solves"] for call in work], [1, 3, 0])
        self.assertEqual([call["offers"] for call in work], [1, 1, 0])
        self.assertEqual([call["solve_cap_reached"] for call in work], [False, True, True])
        np.testing.assert_allclose(result[1], [.3, 0.])
        np.testing.assert_array_equal(result, polished)
        np.testing.assert_array_equal(result, budget.best_x)

    def test_persistent_nonfinite_spread_solves_spend_one_fresh_allowance_per_arm(self):
        x0 = np.array([[0., 0.], [1., 0.], [0., 1.], [.4, .45]])
        param = problem.Instance(
            dict(x0=x0, edges=np.array([(0, 3), (1, 3), (2, 3)]), dist=np.array([.4, .75, .67]),
                 anchor=np.arange(3), anchor_pos=x0[:3]),
            dict(kind="test", n=4, q=2, loss="huber", delta=.1),
        )
        caps = fixed.WorkCaps(gnc_rounds=((1., 1), (1., 1)), polish_lm_iters=2, lm_linear_solves=3,
                              planar_evaluations=3, lift_evaluations=4, positive_height_evaluations=2)
        for arm, module in fixed.ARMS:
            with self.subTest(arm=arm):
                failing = Mock(side_effect=[np.full(2, np.nan)] * caps.lm_linear_solves
                               + [AssertionError("persistent failures must stop at the cap")])
                trace = early.StageGeometry()
                with patch.dict(lm.LINEAR_SOLVERS, cg=failing):
                    positions, budget, work = fixed.fixed_run(import_module(module), param, 5., caps, trace)
                    self.assertIs(lm.LINEAR_SOLVERS["cg"], failing)
                self.assertIs(gnc_v5.weighted_lm, lm.weighted_lm)
                self.assertIs(rubber_band.weighted_lm, lm.weighted_lm)
                self.assertEqual(failing.call_count, caps.lm_linear_solves)
                self.assertEqual([call["tag"] for call in work["lm"]],
                                 ["spread", "warmup", "gnc mu=1", "gnc mu=1", "polish lm"])
                self.assertEqual([call["linear_solves"] for call in work["lm"]], [3, 0, 0, 0, 0])
                self.assertTrue(all(call["solve_cap_reached"] for call in work["lm"]))
                self.assertEqual(budget.log[0][1], "init")
                self.assertEqual(param.violation(positions), 0.)
                self.assertEqual(trace.frames[-1]["stage"], "Returned solution")

    def test_hard_evaluation_cap_preserves_the_best_scored_candidate(self):
        param = single_sensor()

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
            result = lbfgsb.lbfgsb(model, param.x0, budget, minimizer=minimizer)
        np.testing.assert_array_equal(result, np.array([[0., 0.], [.3, 0.]]))
        np.testing.assert_array_equal(result, budget.best_x)
        self.assertEqual(budget.best_f, problem.objective(result, param))
        self.assertEqual(calls, [dict(evaluations=2, cap_reached=True)])


if __name__ == "__main__":
    unittest.main()
