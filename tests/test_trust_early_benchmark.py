"""Verify trial selection and exact stage snapshots without timing a benchmark."""

from collections import defaultdict
import csv
from functools import partial
import io
from itertools import groupby
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import call, patch

import numpy as np

from experiments.team_integration import benchmark_initializer as bench
from experiments.team_integration import benchmark_trust_early as pilot
from pipelines.paths import COURSE, SOLVERS

sys.path[:0] = [str(SOLVERS), str(COURSE)]
import gnc_v5
import problem
from common import runner
from core import budget as clock_budget, pipeline
from optimizers import gnc as gnc_module
from optimizers.dimension_lifting import at_height


class TrustEarlyBenchmarkTests(unittest.TestCase):
    def test_each_arm_occupies_every_position_once_per_instance_and_budget(self):
        limits = {"short": 5., "long": 20.}
        orders = {}
        for reverse in (False, True):
            plan = list(pilot.trial_plan(limits, instances=iter(pilot.INSTANCES), reverse=reverse))
            self.assertEqual(len(plan), 150)
            positions = defaultdict(list)
            blocks = groupby(plan, key=lambda row: (row["repeat"], row["instance"], row["run"]))
            for (repeat, instance, run), rows in blocks:
                with self.subTest(repeat=repeat, instance=instance, run=run, reverse=reverse):
                    arms = list(rows)
                    self.assertEqual([row["order"] for row in arms], [1, 2, 3, 4, 5])
                    self.assertEqual({row["budget_s"] for row in arms}, {limits[run]})
                    self.assertEqual({row["seed"] for row in arms}, {bench.SEED})
                    self.assertCountEqual([(row["arm"], row["solver"]) for row in arms], pilot.ARMS)
                    key = repeat, instance, run
                    names = [row["arm"] for row in arms]
                    if reverse:
                        self.assertEqual(names, orders[key][::-1])
                    else:
                        self.assertNotIn(key, orders)
                        orders[key] = names
                    for row in arms:
                        positions[instance, run, row["arm"]].append(row["order"])
            self.assertEqual(set(orders), {(repeat, instance, run) for repeat in range(1, 6)
                                           for instance in pilot.INSTANCES for run in limits})
            self.assertTrue(all(sorted(slots) == [1, 2, 3, 4, 5] for slots in positions.values()))

    def test_plan_course_and_stage_csv_use_the_same_repeated_trial_order(self):
        param = problem.load(COURSE / "public" / "A_1.npz")
        result = dict(x=param.x0, status="ok", time=1., error="")
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(os.environ),
            patch.object(sys, "path", list(sys.path)),
            patch.object(problem, "load", return_value=param),
            patch.object(bench, "git_metadata", return_value={"git_commit": "test", "git_dirty": False}),
            patch.object(bench, "import_module"),
            patch.object(runner, "run", return_value=result) as course,
            patch.object(pilot, "diagnostic_run", return_value=(result, None)) as stages,
        ):
            printed = io.StringIO()
            with patch.object(sys, "argv", ["benchmark", "plan"]), patch.object(sys, "stdout", printed):
                pilot.main()
            plan = list(csv.DictReader(io.StringIO(printed.getvalue())))
            self.assertEqual(len(plan), 150)
            for mode in ("course", "stages"):
                with (patch.object(sys, "argv", ["benchmark", mode, "--output", directory]),
                      patch("builtins.print")):
                    pilot.main()
                with (Path(directory) / f"{mode}.csv").open(newline="", encoding="utf-8") as stream:
                    actual = [{key: row[key] for key in pilot.PLAN_FIELDS} for row in csv.DictReader(stream)]
                self.assertEqual(actual, plan)
            self.assertEqual(course.call_args_list, [
                call(SOLVERS / f"{row['solver']}.py", "problem", COURSE / "public" / row["instance"],
                     float(row["budget_s"]), root=COURSE, seed=int(row["seed"])) for row in plan
            ])
            stage_plan = [{key: str(trial[key]) for key in pilot.PLAN_FIELDS}
                          for (trial, *_), _kwargs in stages.call_args_list]
            self.assertEqual(stage_plan, plan)

    def test_stage_pass_saves_exact_geometry_and_labels_lifted_objectives(self):
        x0 = np.array([[0., 0.], [.6, 0.]])
        initialized = np.array([[0., 0.], [.4, 0.]])
        warmed = np.array([[0., 0.], [.3, 0.]])
        param = problem.Instance(
            dict(x0=x0, edges=np.array([(0, 1)]), dist=np.array([.2]),
                 anchor=np.array([0]), anchor_pos=x0[:1]),
            dict(kind="test", n=2, q=2, loss="huber", delta=.1),
        )

        def run(param, limit, *, record, warmup_tag):
            def build(_model, _limit):
                def gnc(model, x, budget):
                    def local(_m, x, _rule, _b, **options):
                        return x
                    return gnc_v5.gnc(model, x, budget, .01, local=local)[0]

                return (lambda _m, _b: initialized), [
                    (warmup_tag, lambda _m, _x, _b: warmed), ("gnc", gnc),
                    ("polish lm", lambda _m, x, _b: x), ("polish lbfgsb", lambda _m, x, _b: x),
                ]

            x, budget = pipeline.solve(param, limit, build, record=record)
            record.record_lifting(at_height(x, param.free, .05), elapsed_s=0., stage="3D trial", attempt=1)
            budget.lifting_report = {"status": "checked"}
            return x, budget

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(bench, "perf_counter", return_value=0.),
            patch.object(pilot, "perf_counter", return_value=0.),
            patch.object(pipeline, "perf_counter", return_value=0.),
            patch.object(clock_budget, "perf_counter", return_value=0.),
            patch.object(gnc_module, "perf_counter", return_value=0.),
        ):
            directory = Path(directory)
            cases = [(arm, 1) for arm, _ in pilot.ARMS] + [("trust_early", 2)]
            for arm, repeat in cases:
                with self.subTest(arm=arm, repeat=repeat):
                    trial = dict(instance="test.npz", run="short", arm=arm, repeat=repeat)
                    warmup_tag = "warmup (huber)" if arm == "huber" else "warmup (squared)"
                    solver = SimpleNamespace(run=partial(run, warmup_tag=warmup_tag))
                    result, budget = pilot.diagnostic_run(trial, solver, param, 5., directory=directory)
                    self.assertEqual(result["status"], "ok")
                    np.testing.assert_array_equal(result["x"], warmed)
                    self.assertEqual(bench.stage_metrics(budget)["warmup_objective"], param.objective(warmed))

                    metadata = json.loads((directory / f"test-short-{arm}-repeat{repeat}.json").read_text())
                    self.assertEqual(metadata["repeat"], repeat)
                    with np.load(directory / metadata["positions_file"], allow_pickle=False) as archive:
                        frames = metadata["frames"]
                        for frame in frames:
                            self.assertEqual(frame["objective"], param.objective(archive[frame["positions_key"]]))
                        named = {frame["stage"]: frame for frame in frames}
                        self.assertTrue({"init", warmup_tag, "gnc", "polish lm", "polish lbfgsb",
                                         "upstream incumbent", "Returned solution"} <= named.keys())
                        np.testing.assert_array_equal(archive[named["init"]["positions_key"]], initialized)
                        np.testing.assert_array_equal(archive[named[warmup_tag]["positions_key"]], warmed)
                        self.assertEqual(named["3D trial"]["objective_kind"], "lifted-distance")
                        self.assertEqual(named["3D trial"]["dimension"], 3)
                        self.assertEqual(named["GNC final pass"]["scheduled_alpha"], 0.)
                        self.assertEqual(named["GNC final pass"]["mu"], 1.)
                        alpha = max(frame.get("scheduled_alpha", 0.) for frame in frames)
                        self.assertEqual(alpha, float(arm in ("trust_early", "trust_early_with_initializer")))
            self.assertEqual(len(list(directory.glob("*.npz"))), len(cases))


if __name__ == "__main__":
    unittest.main()
