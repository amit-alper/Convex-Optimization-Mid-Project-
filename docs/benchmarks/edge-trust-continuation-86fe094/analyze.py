"""Validate and summarize the matched edge-trust benchmark archive."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from math import isclose, isfinite
from pathlib import Path

import numpy as np

from common.points import matches_or_beats
from core.budget import TIME_FRACTION
from experiments.edge_trust_continuation import benchmark as matched
from pipelines.paths import COURSE
import problem


REVISION = "86fe0948ac31111e714b09652456b3e107b6bda1"
CONTEXT = ("instance", "run", "repeat", "method")
PHASES = (
    "setup_s", "ordinary_polish_s", "trust_s", "alpha_1_s", "alpha_0_5_s", "alpha_0_s",
    "curvature_s", "lift_s", "height_half_s", "height_eighth_s", "planar_recovery_s", "validation_s",
)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def reduction(before, after):
    return 100 * (before - after) / before


def outcome(value, control):
    if matches_or_beats(value, control) and matches_or_beats(control, value):
        return "tie"
    return "win" if value < control else "loss"


def phases(method, report):
    times = dict.fromkeys(PHASES)
    for key in ("setup_s", "curvature_s", "lift_s", "validation_s"):
        times[key] = report.get(key)
    if method == "lbfgsb" and "validation_s" in report:
        times["ordinary_polish_s"] = report["elapsed_s"] - report["setup_s"] - report["validation_s"]
    elif method == "edge-trust":
        times["trust_s"] = report.get("trust_s")
        stages = {stage["alpha"]: stage for stage in report.get("stages", [])}
        for alpha, key in ((1., "alpha_1_s"), (.5, "alpha_0_5_s"), (0., "alpha_0_s")):
            times[key] = stages.get(alpha, {}).get("runtime_s")
        durations = [stage["validation_s"] for stage in stages.values() if "validation_s" in stage]
        times["validation_s"] = sum(durations) if durations else None
    elif method == "dimension-lifting":
        recovery = {stage["stage"]: stage["runtime_s"] for stage in report.get("recovery", [])}
        for stage, key in (("h/2", "height_half_s"), ("h/8", "height_eighth_s"), ("zero", "planar_recovery_s")):
            times[key] = recovery.get(stage)
    return times


def verify_trial(row, stage, param, x, incumbent):
    key = " ".join(row[field] for field in CONTEXT)
    for field in (*CONTEXT, "seed", "budget_s", "escape_cap_s", "fused", "escape_budget_s", "eligible"):
        check(row[field] == str(stage[field]), f"{key} stage field {field} differs from trial")
    report = stage["report"]
    check(row["status"] == report["status"], f"{key} status differs from stage report")
    check(row["git_commit"] == REVISION and row["git_dirty"] == "False", f"{key} source checkout differs")

    violation = param.violation(x)
    objective = param.objective(x)
    check(violation == 0. and row["feasible"] == "True", f"{key} returned point is infeasible")
    check(isfinite(objective) and objective == float(row["objective"]), f"{key} course score differs")
    check(objective <= incumbent, f"{key} incumbent objective increased")
    check(float(row["gain_pct"]) == reduction(incumbent, objective), f"{key} gain differs")
    if "retained_objective" in report:
        check(report["retained_objective"] == objective, f"{key} retained objective differs from stage report")

    window, elapsed, upstream = (float(row[field]) for field in ("escape_budget_s", "runtime_s", "upstream_s"))
    limit, cap = (float(row[field]) for field in ("budget_s", "escape_cap_s"))
    internal = TIME_FRACTION * limit
    planned_window = max(0., min(cap, internal - upstream))
    check(isclose(window, planned_window, rel_tol=0., abs_tol=1e-9), f"{key} window differs from handoff")
    eligible = window >= matched.MIN_WINDOWS[row["run"]]
    check(str(eligible) == row["eligible"], f"{key} eligibility differs")
    check(str(elapsed <= window) == row["on_time"], f"{key} deadline flag differs")
    return dict(**{field: row[field] for field in CONTEXT}, status=row["status"], eligible=eligible,
                upstream_s=upstream, escape_budget_s=window, runtime_s=elapsed, raw_violation=violation,
                escape_slack_s=window - elapsed, internal_slack_s=internal - upstream - elapsed,
                course_slack_s=limit - upstream - elapsed, **phases(row["method"], report))


def paired_row(rows, incumbent):
    ordinary, trust, lift = (float(rows[method]["objective"]) for method in matched.METHODS)
    first = rows["lbfgsb"]
    return dict(instance=first["instance"], run=first["run"], repeat=first["repeat"],
                escape_budget_s=first["escape_budget_s"], upstream_s=first["upstream_s"],
                eligible=first["eligible"], all_on_time=all(row["on_time"] == "True" for row in rows.values()),
                incumbent_objective=incumbent, lbfgsb_objective=ordinary,
                trust_objective=trust, lift_objective=lift,
                lbfgsb_gain_pct=reduction(incumbent, ordinary), trust_gain_pct=reduction(incumbent, trust),
                lift_gain_pct=reduction(incumbent, lift), trust_vs_lbfgsb_pct=reduction(ordinary, trust),
                trust_vs_lift_pct=reduction(lift, trust), lift_vs_lbfgsb_pct=reduction(ordinary, lift),
                trust_vs_lbfgsb_outcome=outcome(trust, ordinary), trust_vs_lift_outcome=outcome(trust, lift),
                lift_vs_lbfgsb_outcome=outcome(lift, ordinary))


def analyze(archive, output):
    plan = read_csv(archive / "plan.csv")
    trials = read_csv(archive / "trials.csv")
    with (archive / "stages.jsonl").open(encoding="utf-8") as stream:
        stages = [json.loads(line) for line in stream]
    expected = [
        {key: str(value) for key, value in dict(**group, order=order, method=method).items()}
        for group, methods in matched.trial_groups(matched.INSTANCES, tuple(matched.LIMITS), 3)
        for order, method in enumerate(methods, 1)
    ]
    check(plan == expected, "Saved plan differs from the reviewed balanced order")

    groups = defaultdict(list)
    for row, step, planned in zip(trials, stages, plan, strict=True):
        check({field: row[field] for field in matched.PLAN_FIELDS} == planned, "Trial order differs from plan")
        groups[tuple(row[field] for field in CONTEXT[:-1])].append((row, step))

    params = {name: problem.load(COURSE / "public" / f"{name}.npz") for name in matched.INSTANCES}
    pairs, timings = [], []
    for (name, run, repeat), group in groups.items():
        for field in ("positions_file", "incumbent_objective", "upstream_s", "escape_budget_s", "eligible"):
            check(len({row[field] for row, _ in group}) == 1, f"{name} {run} {repeat} has different {field}")
        start, _ = group[0]
        param = params[name]
        check(len(group) == len(matched.METHODS), f"{name} {run} {repeat} is missing an arm")
        with np.load(archive / start["positions_file"], allow_pickle=False) as saved:
            x = saved["incumbent"]
            incumbent = param.objective(x)
            check(param.violation(x) == 0. and incumbent == float(start["incumbent_objective"]),
                  f"{name} {run} {repeat} incumbent failed course validation")
            for row, step in group:
                timings.append(verify_trial(row, step, param, saved[row["method"]], incumbent))
        pairs.append(paired_row({row["method"]: row for row, _ in group}, incumbent))

    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "paired-results.csv", pairs)
    write_csv(output / "stage-runtimes.csv", timings)
    print(f"Source {REVISION} with a clean checkout in all {len(trials)} rows")
    print(f"Reviewed order reproduced in {len(groups)} matched groups")
    print(f"Exact course rescoring and zero raw violation for {len(groups)} incumbents and {len(trials)} returns")
    print(f"Eligible arms {sum(row['eligible'] for row in timings)}/{len(trials)}")
    for field in ("escape_slack_s", "internal_slack_s", "course_slack_s"):
        print(f"{field} on time {sum(row[field] >= 0. for row in timings)}/{len(trials)}, "
              f"minimum {min(row[field] for row in timings):.9f} s")
    print("Arm statuses", dict(Counter(row["status"] for row in trials)))
    trust_stages = Counter((phase["alpha"], phase["status"]) for step in stages if step["method"] == "edge-trust"
                           for phase in step["report"].get("stages", []))
    print("Trust stages by alpha and status", dict(sorted(trust_stages.items())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    analyze(args.archive, args.output)


if __name__ == "__main__":
    main()
