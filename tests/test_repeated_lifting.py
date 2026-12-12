"""Synthetic checks for repeating the reviewed lift and matching its first result."""

import sys
import unittest
from unittest.mock import patch

import numpy as np

from experiments.pipelines.paths import COURSE, SOLVERS

sys.path.insert(0, str(COURSE))
sys.path.insert(0, str(SOLVERS))
import final.lifting as integrated
import final.repeated_lifting as repeated
import problem
from core import budget as clock_budget
from core.budget import Budget
from core.derivatives import Model
from experiments.lifting.repeated_lifting import benchmark
from optimizers import dimension_lifting as lift


class RepeatedLiftingTests(unittest.TestCase):
    def setUp(self):
        self.start = np.array([[0., 0.], [.6, 0.]])
        self.first = np.array([[0., 0.], [.4, 0.]])
        self.second = np.array([[0., 0.], [.2, 0.]])
        self.param = problem.Instance(
            dict(x0=self.start, edges=np.array([(0, 1)]), dist=np.array([.2]),
                 anchor=np.array([0]), anchor_pos=self.start[:1]),
            dict(kind="test", n=2, q=2, loss="huber", delta=.1),
        )
        self.model = Model(self.param)
        self.budget = Budget(self.model, 20., t0=0.)
        self.budget.offer_scored(self.start, self.score(self.start), "upstream", evaluated_at=0.)
        self.now = 4.
        for module in (integrated, lift, clock_budget, benchmark):
            self.enterContext(patch.object(module, "perf_counter", lambda: self.now))

    def score(self, x):
        return problem.objective(x, self.param)

    def mock_attempts(self):
        starts, deadlines, recovery_deadlines = [], [], []

        def prepare(_model, x, score, deadline, report):
            starts.append(x.copy())
            deadlines.append(deadline)
            self.assertEqual(score, self.score(x))
            report.update(verified_modes=1, curvature_s=0.)
            return [], lift.at_height(x, self.param.free, [.01])

        def recover(planar, _lifted, local, deadline, *, gradual, polish):
            self.assertTrue(gradual)
            self.assertIsNone(polish)
            recovery_deadlines.append(deadline)
            point, self.now = (self.first, 8.) if len(starts) == 1 else (self.second, 10.)
            local.offer_scored(point, planar.objective(point), "polished", evaluated_at=self.now)
            return []

        self.enterContext(patch.object(integrated, "prepare_lift", prepare))
        self.enterContext(patch.object(integrated, "recover_planar", recover))
        return starts, deadlines, recovery_deadlines

    def test_fresh_attempt_starts_at_the_first_improvement_and_respects_caps(self):
        starts, deadlines, recoveries = self.mock_attempts()
        report = {}
        repeated.finish_repeated_lifting(self.model, self.budget, report)

        np.testing.assert_array_equal(starts, [self.start, self.first])
        np.testing.assert_allclose(deadlines, [14. - integrated.FINAL_RESERVE_S,
                                               17. - integrated.FINAL_RESERVE_S])
        np.testing.assert_array_equal(recoveries, deadlines)
        self.assertEqual(report["status"], "improved")
        self.assertEqual(report["retained_objective"], self.score(self.first))
        self.assertEqual(report["second_attempt"]["status"], "improved")
        self.assertEqual(report["second_attempt"]["incumbent_objective"], self.score(self.first))
        np.testing.assert_array_equal(self.budget.best_x, self.second)

    def test_second_attempt_requires_first_improvement_and_two_seconds(self):
        for first_status, now, expected in (
            ("kept-incumbent", 8., "first-lift-not-improved"),
            ("no verified negative mode", 8., "first-lift-not-improved"),
            ("improved", 15.001, "insufficient-time"),
            ("improved", 15., "try"),
        ):
            with self.subTest(first_status=first_status, now=now):
                self.now = now
                first = {"status": first_status}
                second = {}
                with patch.object(repeated, "finish_lifting") as run:
                    repeated.finish_second_lift(self.model, self.budget, first, second)
                self.assertAlmostEqual(second["remaining_s"], 17. - now)
                if expected == "try":
                    run.assert_called_once_with(self.model, self.budget, second, polish=None, attempt=2)
                else:
                    run.assert_not_called()
                    self.assertEqual(second["status"], expected)

    def test_late_second_validation_keeps_the_first_improvement(self):
        self.mock_attempts()
        violation = self.param.violation

        def check(x):
            if np.array_equal(x, self.second):
                self.now = self.budget.deadline
            return violation(x)

        report = {}
        with patch.object(self.param, "violation", check):
            repeated.finish_repeated_lifting(self.model, self.budget, report)
        self.assertEqual(report["status"], "improved")
        self.assertEqual(report["second_attempt"]["status"], "validation-cutoff")
        np.testing.assert_array_equal(self.budget.best_x, self.first)
        self.assertEqual(self.budget.best_f, self.score(self.first))

    def test_missing_second_mode_keeps_the_first_improvement(self):
        self.budget.offer_scored(self.first, self.score(self.first), "first", evaluated_at=3.)

        def prepare(_model, x, _score, _deadline, report):
            np.testing.assert_array_equal(x, self.first)
            report["lift_stop"] = "no verified negative mode"
            return [], None

        second = {}
        with (
            patch.object(integrated, "prepare_lift", prepare),
            patch.object(integrated, "recover_planar") as recover,
        ):
            repeated.finish_second_lift(self.model, self.budget, {"status": "improved"}, second)
        recover.assert_not_called()
        self.assertEqual(second["status"], "no verified negative mode")
        np.testing.assert_array_equal(self.budget.best_x, self.first)

    def test_matched_handoff_charges_one_shared_prefix(self):
        self.now = 8.
        self.budget.offer_scored(self.first, self.score(self.first), "first", evaluated_at=8.)
        first = self.budget.lifting_report = {"status": "improved", "elapsed_s": 4.}

        def finish(model, budget, report, second):
            self.assertIs(model, self.model)
            self.assertIs(budget, self.budget)
            self.assertIs(report, first)
            np.testing.assert_array_equal(budget.best_x, self.first)
            self.assertEqual(budget.deadline, 17.)
            self.now = 10.
            budget.offer_scored(self.second, self.score(self.second), "second", evaluated_at=self.now)
            second.update(status="improved", remaining_s=9., lift_s=.7,
                          recovery=[dict(stage="zero", runtime_s=.4, stop="polish finished")])

        with (
            patch.object(benchmark.integrated, "run", return_value=(self.budget.best_x, self.budget)) as single,
            patch.object(benchmark, "finish_second_lift", side_effect=finish) as second,
        ):
            positions, (single_row, repeated_row), reports = benchmark.run_pair(self.param)
        single.assert_called_once_with(self.param, 20.)
        second.assert_called_once()
        np.testing.assert_array_equal(positions[0], self.first)
        np.testing.assert_array_equal(positions[1], self.second)
        self.assertEqual([single_row["runtime_s"], repeated_row["runtime_s"]], [8., 10.])
        self.assertEqual(single_row["remaining_at_handoff_s"], repeated_row["remaining_at_handoff_s"])
        self.assertEqual(repeated_row["remaining_at_return_s"], 7.)
        self.assertEqual(repeated_row["incremental_gain_pct"], 100.)
        self.assertTrue(repeated_row["within_internal_deadline"])
        phases = benchmark.attempt_row("second", reports[1])
        self.assertEqual(phases["lift_s"], .7)
        self.assertEqual(phases["planar_recovery_stop"], "polish finished")


if __name__ == "__main__":
    unittest.main()
