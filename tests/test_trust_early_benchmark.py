"""Verify trial selection and exact stage snapshots without timing a benchmark."""

import json
from itertools import groupby
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from experiments.team_integration import benchmark_initializer as bench
from experiments.team_integration import benchmark_trust_early as pilot
from pipelines.paths import COURSE, SOLVERS

sys.path[:0] = [str(SOLVERS), str(COURSE)]
import gnc_v5
import problem
from core import budget as clock_budget, pipeline
from optimizers import gnc as gnc_module
from optimizers.dimension_lifting import at_height


class TrustEarlyBenchmarkTests(unittest.TestCase):
    def test_three_matched_arms_in_each_official_case(self):
        limits = {"short": 5., "long": 20.}
        for reverse in (False, True):
            plan = list(bench.trial_plan(limits, instances=pilot.INSTANCES, arms=pilot.ARMS, reverse=reverse))
            self.assertEqual(len(plan), 18)
            cases = groupby(plan, key=lambda row: (row["instance"], row["budget_s"]))
            for (instance, budget), rows in cases:
                with self.subTest(instance=instance, budget=budget, reverse=reverse):
                    arms = list(rows)
                    self.assertIn(instance, pilot.INSTANCES)
                    self.assertIn(budget, limits.values())
                    self.assertEqual([row["order"] for row in arms], [1, 2, 3])
                    self.assertEqual({row["seed"] for row in arms}, {bench.SEED})
                    self.assertEqual([(row["arm"], row["solver"]) for row in arms],
                                     list(pilot.ARMS[::-1] if reverse else pilot.ARMS))

    def test_stage_pass_saves_exact_geometry_and_labels_lifted_objectives(self):
        x0 = np.array([[0., 0.], [.6, 0.]])
        initialized = np.array([[0., 0.], [.4, 0.]])
        warmed = np.array([[0., 0.], [.3, 0.]])
        param = problem.Instance(
            dict(x0=x0, edges=np.array([(0, 1)]), dist=np.array([.2]),
                 anchor=np.array([0]), anchor_pos=x0[:1]),
            dict(kind="test", n=2, q=2, loss="huber", delta=.1),
        )

        def run(param, limit, *, record):
            def build(_model, _limit):
                def gnc(model, x, budget):
                    def local(_m, x, _rule, _b, **options):
                        return x
                    return gnc_v5.gnc(model, x, budget, .01, local=local)[0]

                return (lambda _m, _b: initialized), [
                    ("warmup (squared)", lambda _m, _x, _b: warmed), ("gnc", gnc),
                    ("polish lm", lambda _m, x, _b: x), ("polish lbfgsb", lambda _m, x, _b: x),
                ]

            x, budget = pipeline.solve(param, limit, build, record=record)
            record.record_lifting(at_height(x, param.free, .05), elapsed_s=0., stage="3D trial", attempt=1)
            budget.lifting_report = {"status": "checked"}
            return x, budget

        trial = dict(instance="test.npz", run="short", arm="trust_early")
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(bench, "perf_counter", return_value=0.),
            patch.object(pilot, "perf_counter", return_value=0.),
            patch.object(pipeline, "perf_counter", return_value=0.),
            patch.object(clock_budget, "perf_counter", return_value=0.),
            patch.object(gnc_module, "perf_counter", return_value=0.),
        ):
            directory = Path(directory)
            result, _ = pilot.diagnostic_run(trial, SimpleNamespace(run=run), param, 5., directory=directory)
            metadata = json.loads(next(directory.glob("*.json")).read_text(encoding="utf-8"))
            with np.load(directory / metadata["positions_file"], allow_pickle=False) as archive:
                frames = metadata["frames"]
                for frame in frames:
                    self.assertEqual(frame["objective"], problem.objective(archive[frame["positions_key"]], param))
                named = {frame["stage"]: frame for frame in frames}
                self.assertTrue({"init", "warmup (squared)", "gnc", "polish lm", "polish lbfgsb",
                                 "upstream incumbent", "Returned solution"} <= named.keys())
                np.testing.assert_array_equal(archive[named["init"]["positions_key"]], initialized)
                np.testing.assert_array_equal(archive[named["warmup (squared)"]["positions_key"]], warmed)
                self.assertEqual(named["3D trial"]["objective_kind"], "lifted-distance")
                self.assertEqual(named["3D trial"]["dimension"], 3)
                self.assertEqual(named["GNC final pass"]["scheduled_alpha"], 0.)
                self.assertEqual(named["GNC final pass"]["mu"], 1.)
                self.assertTrue(any(frame.get("scheduled_alpha") == 1. for frame in frames))
        self.assertEqual(result["status"], "ok")
        np.testing.assert_array_equal(result["x"], warmed)


if __name__ == "__main__":
    unittest.main()
