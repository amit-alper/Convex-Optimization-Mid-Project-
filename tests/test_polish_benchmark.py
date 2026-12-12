"""Regression coverage for the isolated polishing benchmark's scoring."""

import sys
import unittest
from unittest.mock import patch

import numpy as np

from experiments.pipelines.paths import COURSE, SOLVERS

sys.path.insert(0, str(COURSE))
sys.path.insert(0, str(SOLVERS))
import problem
from core import budget as budget_module
from experiments.polish.lbfgsb_polish import polish_benchmark as benchmark


class PolishBenchmarkTests(unittest.TestCase):
    def test_scores_unlogged_trials_and_excludes_infeasible_and_late_points(self):
        start = np.array([[0.0, 0.0], [0.9, 0.0]])
        better = np.array([[0.0, 0.0], [0.5, 0.0]])
        infeasible = np.array([[0.0, 0.0], [-0.25, 0.0]])
        optimum = np.array([[0.0, 0.0], [0.25, 0.0]])
        param = problem.Instance(
            dict(edges=np.array([[0, 1]]), dist=np.array([0.25]), anchor=np.array([0]),
                 anchor_pos=start[:1], x0=start),
            dict(kind="test", n=2, q=2, loss="huber", delta=0.1),
        )
        expected = problem.objective(better, param)

        for method, module, name, evaluation in (
            ("BB-PGD", benchmark, "bb_pgd", "objective"),
            ("weighted LM", benchmark, "weighted_lm", "residuals"),
            ("L-BFGS-B", benchmark.lbfgsb_module, "lbfgsb", "objective"),
        ):
            with self.subTest(method=method):
                now = 0.0

                def clock():
                    return now

                def polish(model, x, *_args, **_kwargs):
                    nonlocal now
                    evaluate = getattr(model, evaluation)
                    now = 0.2
                    evaluate(infeasible)
                    now = 0.5
                    evaluate(better)
                    now = 1.001
                    evaluate(optimum)
                    return x

                with patch.object(budget_module, "perf_counter", clock), patch.object(module, name, polish):
                    summary, trace = benchmark.run_trial("test", 1, method, param, start)

                self.assertEqual(summary["best_in_budget"], expected)
                self.assertEqual(summary["best_in_budget_at_s"], 0.5)
                self.assertEqual(summary["budget_offers"], 1)
                self.assertEqual(summary["graded_evaluations"], 4)
                self.assertEqual(summary["final_objective"], problem.objective(start, param))
                self.assertEqual([row["elapsed_s"] for row in trace], [0.0, 0.5])


if __name__ == "__main__":
    unittest.main()
