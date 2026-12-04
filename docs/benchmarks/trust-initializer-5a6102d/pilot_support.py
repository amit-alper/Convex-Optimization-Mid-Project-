"""Record stage timings or repeat primary course regressions from the repository root."""

import argparse
import csv
import json
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

sys.path.insert(0, str(Path.cwd()))
from experiments.team_integration import benchmark_initializer as pilot
from pipelines.paths import COURSE, SOLVERS


def regressions(path):
    sys.path.insert(0, str(COURSE))
    from common.points import matches_or_beats

    pairs = {}
    with path.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            key = row["instance"], row["run"]
            pairs.setdefault(key, {})[row["arm"]] = row
    selected = set()
    for key, arms in pairs.items():
        reviewed, trust = arms["reviewed"], arms["trust"]
        if reviewed["status"] != "ok" or not reviewed["objective"]:
            if trust["status"] != "ok":
                selected.add(key)
            continue
        if trust["status"] != "ok" or not trust["objective"]:
            selected.add(key)
        elif reviewed["feasible"] == "True" and trust["feasible"] != "True":
            selected.add(key)
        elif not matches_or_beats(float(trust["objective"]), float(reviewed["objective"])):
            selected.add(key)
    return selected


def time_steps(run_steps, samples):
    def record(model, initialize, steps, budget, **options):
        def measure(name, fn):
            def call(*args):
                started = perf_counter()
                try:
                    return fn(*args)
                finally:
                    ended = perf_counter()
                    samples.append({
                        "stage": name,
                        "started_s": started - budget.t0,
                        "finished_s": ended - budget.t0,
                        "runtime_s": ended - started,
                        "deadline_s": budget.deadline - budget.t0,
                    })
            return call

        measured_steps = [(name, measure(name, step)) for name, step in steps]
        return run_steps(model, measure("init", initialize), measured_steps, budget, **options)
    return record


def run_diagnostics(plan, output):
    sys.path[:0] = [str(SOLVERS), str(COURSE)]
    import numpy as np
    from core import pipeline

    measure = pilot.run_stages
    run_steps = pipeline.run_steps
    trials = iter(plan)
    position_dir = output.with_suffix("").with_name(output.stem + "-positions")
    position_dir.mkdir()
    with output.with_suffix(".jsonl").open("x", encoding="utf-8") as details:
        def probe(solver, param, limit):
            trial = next(trials)
            assert trial["solver"] == solver.__name__ and trial["budget_s"] == limit
            samples = []
            with patch.object(pipeline, "run_steps", time_steps(run_steps, samples)):
                result, budget = measure(solver, param, limit)
            row = dict(**trial, status=result["status"], error=result["error"],
                       runtime_s=result["time"], stage_calls=samples)
            if budget is not None:
                row.update(internal_deadline_s=budget.deadline - budget.t0, budget_log=budget.log,
                           initialization_method=getattr(budget, "initialization_method", "reviewed"),
                           best_tag=budget.best_tag, best_objective=budget.best_f,
                           lifting=budget.lifting_report)
            if result["x"] is not None:
                stem = Path(trial["instance"]).stem
                position_path = position_dir / f"{stem}-{trial['run']}-{trial['arm']}.npz"
                np.savez_compressed(position_path, x=result["x"])
                row["positions"] = str(position_path.relative_to(output.parent))
            details.write(json.dumps(row, default=np.generic.item) + "\n")
            details.flush()
            return result, budget

        with output.open("x", encoding="utf-8", newline="") as stream:
            with patch.object(pilot, "run_stages", probe):
                pilot.benchmark(plan, "stages", stream, pilot.git_metadata())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("stages", "course"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--regressions-from", type=Path)
    args = parser.parse_args()
    limits = json.loads((COURSE / "package.json").read_text(encoding="utf-8"))["runs"]
    plan = list(pilot.trial_plan(limits, reverse=args.regressions_from is not None))
    if args.regressions_from is not None:
        selected = regressions(args.regressions_from)
        plan = [trial for trial in plan if (trial["instance"], trial["run"]) in selected]
        with args.output.with_name(args.output.stem + "-plan.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=pilot.PLAN_FIELDS)
            writer.writeheader()
            writer.writerows(plan)
        if not plan:
            print("Primary course pass found no material regressions to repeat.")
            return
    if args.mode == "stages":
        run_diagnostics(plan, args.output)
    else:
        checkout = pilot.git_metadata()
        with args.output.open("x", encoding="utf-8", newline="") as stream:
            pilot.benchmark(plan, "course", stream, checkout)


if __name__ == "__main__":
    main()
