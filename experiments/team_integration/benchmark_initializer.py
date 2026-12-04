"""Compare the reviewed and trust-initialized solvers in sequential, paired trials."""

import argparse
import csv
from importlib import import_module
import json
from math import isfinite
import os
from pathlib import Path
import sys
from time import perf_counter

from pipelines.benchmark import SEED, git_metadata
from pipelines.paths import COURSE, SOLVERS


INSTANCES = ("A_1.npz", "B_1.npz", "C_1.npz", "D_1.npz")
ARMS = (
    ("reviewed", "gnc_v5_lbfgsb_combined_lifting"),
    ("trust", "gnc_v5_lbfgsb_trust_initializer_trial"),
)
STAGE_TAGS = {
    "warmup_objective": "warmup (squared)",
    "gnc_objective": "gnc",
    "polish_lm_objective": "polish lm",
    "polish_lbfgsb_objective": "polish lbfgsb",
}
LIFT_FIELDS = ("status", "entry_s", "incumbent_objective", "retained_objective", "gain_pct")
PLAN_FIELDS = ("instance", "run", "budget_s", "order", "arm", "solver", "seed")
BALANCED_PLAN_FIELDS = ("instance", "run", "budget_s", "repeat", "order", "arm", "solver", "seed")
RESULT_FIELDS = ("status", "objective", "runtime_s", "feasible", "violation", "peak_memory_mb",
                 "error", "git_commit", "git_dirty")
STAGE_FIELDS = (
    "initialization_method", "init_offer", "init_scored_s", "init_objective", *STAGE_TAGS,
    "upstream_best_objective", "recipe_error",
    *(f"lift{attempt}_{field}" for attempt in (1, 2) for field in LIFT_FIELDS),
)


def trial_plan(limits, *, instances=INSTANCES, arms=ARMS, reverse=False):
    arms = arms[::-1] if reverse else arms
    for instance in instances:
        for run in ("short", "long"):
            for order, (arm, solver) in enumerate(arms, 1):
                yield dict(instance=instance, run=run, budget_s=limits[run], order=order,
                           arm=arm, solver=solver, seed=SEED)


def balanced_trial_plan(limits, *, instances, arms, reverse=False, offsets=None):
    """Shift arm labels through each position once per instance and budget."""
    instances = tuple(instances)
    count = len(arms)
    offsets = range(count) if offsets is None else offsets
    for shift in range(count):
        ordered = tuple(arms[(shift + offset) % count] for offset in offsets)
        for trial in trial_plan(limits, instances=instances, arms=ordered, reverse=reverse):
            yield dict(trial, repeat=shift + 1)


def stage_metrics(budget):
    if budget is None:
        return {}
    offers = {tag: (elapsed, score) for elapsed, tag, score in budget.log if isfinite(score)}
    init_offer = next((tag for tag in ("init", "init (fallback x0)") if tag in offers), None)
    init_time, init_score = offers.get(init_offer, (None, None))
    # Use all validated upstream offers, including any cached L-BFGS-B scores.
    upstream_best = min((score for _, tag, score in budget.log
                         if isfinite(score) and not tag.startswith("lift ")), default=None)
    metrics = dict(initialization_method=getattr(budget, "initialization_method", "reviewed"),
                   init_offer=init_offer, init_scored_s=init_time, init_objective=init_score,
                   upstream_best_objective=upstream_best, recipe_error=budget.recipe_error)
    for field, tag in STAGE_TAGS.items():
        metrics[field] = offers.get(tag, (None, None))[1]
    if metrics["warmup_objective"] is None:
        metrics["warmup_objective"] = offers.get("warmup (huber)", (None, None))[1]

    first = budget.lifting_report
    for attempt, report in enumerate((first, first.get("second_attempt", {})), 1):
        before, after = report.get("incumbent_objective"), report.get("retained_objective")
        gain = None
        if before is not None and after is not None:
            gain = 100 * (before - after) / before if before > 0 else 0.
        for field in LIFT_FIELDS:
            metrics[f"lift{attempt}_{field}"] = gain if field == "gain_pct" else report.get(field)
    return metrics


def run_stages(solver, param, limit, *, record=None):
    """Measure a diagnostic run using the requested recorder."""
    started = perf_counter()
    try:
        x, budget = solver.run(param, limit, record=record)
    except Exception as error:
        return dict(x=None, time=perf_counter() - started, status="error", error=str(error)), None
    elapsed = perf_counter() - started
    return dict(x=x, time=elapsed, status="ok" if elapsed <= limit else "late", error=""), budget


def benchmark(plan, mode, output, checkout, *, stage_runner=None, plan_fields=PLAN_FIELDS):
    sys.path.insert(0, str(COURSE))
    from common import runner
    os.environ.update(runner.SINGLE_THREAD_ENV)
    os.environ["BLIS_NUM_THREADS"] = "1"

    import numpy as np
    import problem

    fields = plan_fields + RESULT_FIELDS
    if mode == "stages":
        sys.path.insert(0, str(SOLVERS))
        fields += STAGE_FIELDS
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    for trial in plan:
        instance = COURSE / "public" / trial["instance"]
        param = problem.load(instance)
        solver, limit, seed = trial["solver"], trial["budget_s"], trial["seed"]
        budget = None
        if mode == "course":
            result = runner.run(SOLVERS / f"{solver}.py", "problem", instance, limit, root=COURSE, seed=seed)
        else:
            module = import_module(solver)
            np.random.seed(seed)
            if stage_runner is None:
                result, budget = run_stages(module, param, limit)
            else:
                result, budget = stage_runner(trial, module, param, limit)

        objective = runner.value(problem, param, result)
        status = "invalid" if result["status"] == "ok" and objective is None else result["status"]
        violation = None if result["x"] is None else param.violation(result["x"])
        row = dict(**trial, **checkout, status=status, objective=objective, runtime_s=result["time"],
                   feasible=None if violation is None else violation <= param.feas_tol, violation=violation,
                   peak_memory_mb=result.get("peak_mem_mb"), error=result["error"], **stage_metrics(budget))
        writer.writerow(row)
        output.flush()
        position = f"repeat {trial['repeat']} position {trial['order']} " if "repeat" in trial else ""
        print(trial["instance"], f"{limit:g}s", f"{position}{trial['arm']}", status, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "course", "stages"),
                        help="print the schedule, run the grader, or collect stage diagnostics")
    parser.add_argument("--output", type=Path, help="path for a new CSV in course or stages mode")
    parser.add_argument("--reverse", action="store_true", help="run the trust arm first within each pair")
    args = parser.parse_args()

    limits = json.loads((COURSE / "package.json").read_text(encoding="utf-8"))["runs"]
    plan = trial_plan(limits, reverse=args.reverse)
    if args.mode == "plan":
        writer = csv.DictWriter(sys.stdout, fieldnames=PLAN_FIELDS)
        writer.writeheader()
        writer.writerows(plan)
        return
    if args.output is None:
        parser.error("--output is required in course and stages modes")

    checkout = git_metadata()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="") as output:
        benchmark(plan, args.mode, output, checkout)


if __name__ == "__main__":
    main()
