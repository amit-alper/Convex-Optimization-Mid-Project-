"""Compare single and repeated lifting from a shared first-lift incumbent."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

import gnc_v5_lbfgsb_lifting as integrated
from gnc_v5_lbfgsb_repeated_lifting import finish_second_lift
import problem
from experiments.dimension_lifting.benchmark import write_csv
from pipelines.paths import COURSE


INSTANCES = ("D_1", "D_2")
REPEATS = 3
MATERIAL_GAIN_PCT = 0.01


def run_pair(param):
    """Measure one first lift, then reuse its live incumbent and deadline."""
    x, budget = integrated.run(param, integrated.LONG_BUDGET_S)
    if budget is None or budget.best_x is None:
        raise RuntimeError("The integrated solver returned no incumbent")
    single_x = x.copy()
    single_score = budget.best_f
    first = budget.lifting_report
    handoff = perf_counter()

    second = {}
    finish_second_lift(budget.model, budget, first, second)
    finished = perf_counter()
    repeated_x = budget.best_x
    scores = []
    for point, scored in ((single_x, single_score), (repeated_x, budget.best_f)):
        if param.violation(point) != 0:
            raise RuntimeError("A matched arm returned an infeasible point")
        objective = problem.objective(point, param)
        if not np.isclose(objective, scored, rtol=1e-12, atol=0.):
            raise RuntimeError("The retained score differs from the course objective")
        scores.append(objective)
    if scores[1] > scores[0]:
        raise RuntimeError("Repeated lifting increased the final objective")

    shared = dict(handoff_s=handoff - budget.t0, remaining_at_handoff_s=budget.deadline - handoff,
                  internal_budget_s=budget.deadline - budget.t0, first_objective=scores[0],
                  first_status=first["status"])
    rows = []
    for arm, objective, returned, stop in (
        ("single", scores[0], handoff, "single-lift-arm"),
        ("repeated", scores[1], finished, second["status"]),
    ):
        gain = 100 * (scores[0] - objective) / scores[0] if scores[0] > 0. else 0.
        rows.append(dict(**shared, arm=arm, objective=objective, incremental_gain_pct=gain,
                         material_gain=gain > MATERIAL_GAIN_PCT, runtime_s=returned - budget.t0,
                         remaining_at_return_s=budget.deadline - returned,
                         within_internal_deadline=returned <= budget.deadline,
                         on_time=returned - budget.t0 <= integrated.LONG_BUDGET_S, second_status=stop))
    return (single_x, repeated_x), rows, (first, second)


def attempt_row(attempt, report):
    recovery = {stage["stage"]: stage for stage in report.get("recovery", [])}
    row = dict(attempt=attempt, status=report["status"], remaining_at_entry_s=report.get("remaining_s"))
    for key in ("entry_s", "cap_s", "elapsed_s", "setup_s", "curvature_s", "curvature_stop",
                "verified_modes", "lift_s", "lift_stop", "lift_evaluations", "validation_s",
                "incumbent_objective", "retained_objective"):
        row[key] = report.get(key)
    for stage, name in (("h/2", "half_height"), ("h/8", "eighth_height"), ("zero", "planar_recovery")):
        phase = recovery.get(stage, {})
        row[f"{name}_s"] = phase.get("runtime_s")
        row[f"{name}_stop"] = phase.get("stop")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for paired results and incumbents")
    available = {path.stem: path for path in (COURSE / "public").glob("*.npz")}
    parser.add_argument("--only", nargs="+", choices=sorted(available), default=INSTANCES,
                        help="public instance names without the .npz suffix")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    trials, attempts = [], []
    for name in dict.fromkeys(args.only):
        for repeat in range(1, REPEATS + 1):
            np.random.seed(0)
            param = problem.load(available[name])
            positions, rows, reports = run_pair(param)
            archive = f"{name}-{repeat}.npz"
            np.savez_compressed(args.output / archive, single=positions[0], repeated=positions[1])
            context = dict(instance=name, repeat=repeat, seed=0, incumbent_file=archive,
                           budget_s=integrated.LONG_BUDGET_S)
            trials.extend(dict(**context, **row) for row in rows)
            attempts.extend(dict(**context, **attempt_row(attempt, report))
                            for attempt, report in zip(("first", "second"), reports, strict=True))
            result = rows[-1]
            print(f"{name} pair {repeat}: {result['incremental_gain_pct']:+.5f}% "
                  f"gain, {result['remaining_at_return_s']:.3f}s left, {result['second_status']}", flush=True)
    write_csv(args.output / "trials.csv", trials)
    write_csv(args.output / "attempts.csv", attempts)


if __name__ == "__main__":
    main()
