"""Compare five solver arms at official budgets in balanced execution orders."""

import argparse
import csv
from functools import partial
import json
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

from experiments.team_integration import benchmark_initializer as bench
from pipelines.paths import COURSE


INSTANCES = ("B_1.npz", "C_1.npz", "D_1.npz")
ARMS = (
    ("reviewed", "gnc_v5_lbfgsb_combined_lifting"),
    ("trusted_squared", "gnc_v5_lbfgsb_trusted_warmup"),
    ("huber", "gnc_v5_lbfgsb_huber_warmup"),
    ("trust_early", "gnc_v5_lbfgsb_trust_early"),
    ("trust_early_with_initializer", "gnc_v5_lbfgsb_trust_early_with_initializer"),
)
PLAN_FIELDS = ("instance", "run", "budget_s", "repeat", "order", "arm", "solver", "seed")
FADING_ARMS = {"trust_early", "trust_early_with_initializer"}


def trial_plan(limits, *, instances=INSTANCES, reverse=False):
    # Shift the arm labels through every column of a five-order Latin square.
    offsets = (0, 1, 4, 2, 3)
    instances = tuple(instances)
    for shift in range(len(ARMS)):
        ordered = tuple(ARMS[(shift + offset) % len(ARMS)] for offset in offsets)
        for trial in bench.trial_plan(limits, instances=instances, arms=ordered, reverse=reverse):
            yield dict(trial, repeat=shift + 1)


class StageGeometry:
    """Collect stage positions inside the solver and score them after the call."""

    def __init__(self):
        self.positions = {}
        self.frames = []

    def capture(self, positions, stage, elapsed_s, **details):
        key = f"frame_{len(self.frames)}"
        self.positions[key] = positions.copy()
        self.frames.append(dict(positions_key=key, stage=stage, elapsed_s=elapsed_s, **details))

    def record_stage(self, positions, *, iteration, elapsed_s, stage):
        if stage == "Returned solution":
            self.capture(positions, stage, elapsed_s)

    def record_lifting(self, positions, *, elapsed_s, stage, attempt):
        self.capture(positions, stage, elapsed_s, attempt=attempt)

    def wrap_steps(self, run_steps):
        def observe_steps(model, initialize, steps, budget, **options):
            def observe(name, step):
                def call(*args):
                    started = perf_counter()
                    positions = step(*args)
                    finished = perf_counter()
                    self.capture(positions, name, finished - budget.t0, runtime_s=finished - started)
                    return positions
                return call

            observed = [(name, observe(name, step)) for name, step in steps]
            incumbent = run_steps(model, observe("init", initialize), observed, budget, **options)
            if incumbent is not None:
                self.capture(incumbent, "upstream incumbent", budget.elapsed())
            return incumbent

        return observe_steps

    def round_observer(self, exponent):
        def observe(positions, mu, initial_mu, budget, *, final):
            self.capture(positions, "GNC final pass" if final else "GNC round", budget.elapsed(),
                         mu=mu, initial_mu=initial_mu, scheduled_alpha=exponent(mu, initial_mu))
        return observe

    def save(self, output, param, metadata):
        import numpy as np

        for frame in self.frames:
            positions = self.positions[frame["positions_key"]]
            course_geometry = positions.shape[1] == param.q
            frame.update(dimension=positions.shape[1], objective=param.objective(positions),
                         objective_kind="course" if course_geometry else "lifted-distance")
            if course_geometry:
                frame["violation"] = param.violation(positions)

        positions_file = output.with_suffix(".npz")
        with positions_file.open("xb") as stream:
            np.savez_compressed(stream, **self.positions)
        with output.with_suffix(".json").open("x", encoding="utf-8") as stream:
            json.dump(dict(**metadata, positions_file=positions_file.name, frames=self.frames),
                      stream, indent=2, default=np.generic.item)
            stream.write("\n")


def diagnostic_run(trial, solver, param, limit, *, directory):
    import gnc_v5
    from core import pipeline
    from refinement.trust_early import trust_exponent

    trace = StageGeometry()
    trace.capture(param.x0, "course start", 0.0)

    def no_trust(_mu, _initial_mu):
        return 0.0

    exponent = trust_exponent if trial["arm"] in FADING_ARMS else no_trust
    observe_round = trace.round_observer(exponent)
    gnc = partial(gnc_v5.gnc, observe_round=observe_round)
    with (
        patch.object(gnc_v5, "gnc", gnc),
        patch.object(pipeline, "run_steps", trace.wrap_steps(pipeline.run_steps)),
    ):
        result, budget = bench.run_stages(solver, param, limit, record=trace)
    metadata = dict(**trial, status=result["status"], runtime_s=result["time"], error=result["error"])
    if budget is not None:
        metadata.update(budget_log=budget.log, best_tag=budget.best_tag, lifting=budget.lifting_report)
    stem = Path(trial["instance"]).stem
    trace.save(directory / f"{stem}-{trial['run']}-{trial['arm']}-repeat{trial['repeat']}", param, metadata)
    return result, budget


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "course", "stages"))
    parser.add_argument("--output", type=Path, help="results directory for course or stages mode")
    parser.add_argument("--only", nargs="+", choices=("A_1.npz", *INSTANCES), default=INSTANCES)
    parser.add_argument("--reverse", action="store_true", help="mirror each balanced arm order")
    args = parser.parse_args()

    limits = json.loads((COURSE / "package.json").read_text(encoding="utf-8"))["runs"]
    plan = trial_plan(limits, instances=dict.fromkeys(args.only), reverse=args.reverse)
    if args.mode == "plan":
        writer = csv.DictWriter(sys.stdout, fieldnames=PLAN_FIELDS)
        writer.writeheader()
        writer.writerows(plan)
        return
    if args.output is None:
        parser.error("--output is required in course and stages modes")

    checkout = bench.git_metadata()
    args.output.mkdir(parents=True, exist_ok=True)
    stage_runner = None
    if args.mode == "stages":
        directory = args.output / "geometry"
        directory.mkdir()
        stage_runner = partial(diagnostic_run, directory=directory)
    with (args.output / f"{args.mode}.csv").open("x", encoding="utf-8", newline="") as stream:
        bench.benchmark(plan, args.mode, stream, checkout, stage_runner=stage_runner, plan_fields=PLAN_FIELDS)


if __name__ == "__main__":
    main()
