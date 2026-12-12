"""Exercise mixed-dimensional traces and playback data on a two-node instance."""

import json
import re
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from experiments.pipelines.convergence_trace import Trace
from experiments.pipelines.paths import COURSE, SOLVERS
from visualization.render_trace import render_trajectories

sys.path.insert(0, str(COURSE))
sys.path.insert(0, str(SOLVERS))
import problem
import final.lifting as integrated
import final.repeated_lifting as repeated
from core import budget as budget_module
from core.budget import Budget
from core.derivatives import Model
from optimizers import dimension_lifting as lift, height_recovery as recovery


class TrajectoryTests(unittest.TestCase):
    def setUp(self):
        self.start = np.array([[0., 0.], [.1, 0.]])
        self.param = problem.Instance(
            dict(x0=self.start, edges=np.array([(0, 1)]), dist=np.array([.4]),
                 anchor=np.array([0]), anchor_pos=self.start[:1]),
            dict(kind="test", n=2, q=2, loss="huber", delta=.1),
        )

    def test_legacy_archive_and_lifted_frames_keep_separate_coordinates(self):
        lifted = lift.at_height(self.start, self.param.free, [.05])
        with tempfile.TemporaryDirectory() as directory:
            legacy = Path(directory) / "legacy.npz"
            np.savez(legacy, instance="test.npz", label="Original", positions=[self.start], iterations=[0], elapsed_s=[1.])
            trace = Trace.load(legacy)
            self.assertEqual(trace.stages, ["Recorded iterate"])
            trace.record_lifting(lifted, elapsed_s=2., stage="Bounded 3D lift", attempt=1)
            trace.record_lifting(self.start, elapsed_s=3., stage="Planar recovery candidate", attempt=1)
            lifted[:] = 0
            new = Path(directory) / "mixed.npz"
            trace.save(new)
            loaded = Trace.load(new)
        self.assertEqual([frame.positions.shape[1] for frame in loaded.lifting], [3, 2])
        self.assertEqual([frame.elapsed_s for frame in loaded.lifting], [2., 3.])
        self.assertEqual(loaded.lifting[0].positions[1, 2], .05)
        np.testing.assert_array_equal(loaded.positions[0], self.start)

    def test_two_attempts_record_actual_stages_and_preserve_solver_choices(self):
        def solve(trace):
            now = 4.
            model = Model(self.param)
            budget = Budget(model, 20., t0=0., record=trace)
            endpoints = iter((.2, .3))

            def minimize(evaluate, vector, **_options):
                nonlocal now
                now += .01
                evaluate(vector)
                return SimpleNamespace(message="test stop")

            def polish(planar, x, local):
                nonlocal now
                now += .02
                candidate = x.copy()
                candidate[1, 0] = next(endpoints)
                local.offer_scored(candidate, planar.objective(candidate), "candidate")

            report = {}
            with ExitStack() as stack:
                for module in (budget_module, integrated, lift, recovery):
                    stack.enter_context(patch.object(module, "perf_counter", lambda: now))
                stack.enter_context(patch.object(lift, "minimize", minimize))
                budget.offer(self.start, "polish lbfgsb")
                repeated.finish_repeated_lifting(model, budget, report, polish=polish)
                budget.record_final(budget.best_x)
            return budget.best_x, report

        trace = Trace("test.npz")
        baseline, plain_report = solve(None)
        result, report = solve(trace)
        np.testing.assert_array_equal(result, baseline)
        self.assertEqual(report, plain_report)
        self.assertEqual(report["second_attempt"]["status"], "improved")
        self.assertEqual(trace.stages[0], "polish lbfgsb")
        self.assertEqual(trace.stages[-1], "Returned solution")
        for attempt in (1, 2):
            frames = [frame for frame in trace.lifting if frame.attempt == attempt]
            self.assertEqual(list(dict.fromkeys(frame.stage for frame in frames)), [
                "Curvature analysis", "Bounded 3D lift", "Height reduction h/2", "Height reduction h/8",
                "Planar recovery candidate", "Retained planar point (improved)",
            ])
            self.assertEqual({frame.positions.shape[1] for frame in frames}, {2, 3})
            self.assertTrue(all(np.array_equal(frame.positions[0], np.zeros(frame.positions.shape[1]))
                                for frame in frames))
        first_retained = [frame.positions for frame in trace.lifting if frame.attempt == 1][-1]
        second_start = next(frame.positions for frame in trace.lifting if frame.attempt == 2)
        np.testing.assert_array_equal(second_start, first_retained)

    def test_interactive_payload_keeps_objectives_and_time_axes_separate(self):
        original = Trace("test.npz", "Original </script>")
        original.record(self.start, iteration=0, elapsed_s=.5, stage="init")
        combined = Trace("test.npz", "Combined")
        combined.record(self.start, iteration=0, elapsed_s=1.)
        lifted = lift.at_height(self.start, self.param.free, [.05])
        combined.record_lifting(lifted, elapsed_s=2., stage="Bounded 3D lift", attempt=2)
        combined.record_lifting(self.start, elapsed_s=3., stage="Planar recovery candidate", attempt=2)

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "comparison.html"
            render_trajectories([original, combined], problem, self.param, output)
            html = output.read_text(encoding="utf-8")
        match = re.search(r'id="viewer-data">(.*?)</script>', html)
        data = json.loads(match.group(1))
        self.assertEqual(data["runs"][0]["label"], "Original </script>")
        self.assertEqual(data["runs"][0]["planar"][0]["time"], .5)
        self.assertEqual(data["anchors"], [[0., 0.]])
        track = data["runs"][1]["lifting"]
        self.assertEqual([frame["dimension"] for frame in track], [3, 2])
        self.assertEqual([frame["score"] for frame in track], [self.param.objective(lifted), self.param.objective(self.start)])
        self.assertEqual([frame["attempt"] for frame in track], [2, 2])
        self.assertIn("Official planar objective", html)
        self.assertIn("Lifted objective", html)
        self.assertNotRegex(html, r'<(?:script|link|img)\b[^>]*\b(?:src|href)=')


if __name__ == "__main__":
    unittest.main()
