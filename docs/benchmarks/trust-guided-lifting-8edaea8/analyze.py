"""Verify saved layouts and summarize the reviewed lifting comparison."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from math import isclose, isfinite
from pathlib import Path

import numpy as np

from common.points import matches_or_beats
from experiments.trust_guided_lifting import benchmark as matched
from optimizers.dimension_lifting import CURVATURE_CAP_S, MODE_COUNT
from pipelines.paths import COURSE
import problem


REVISION = "8edaea8142d9bb82141c0af0b8c75d37b977f1a3"
GROUP_FIELDS = ("instance", "run", "repeat")
ORIGINAL, SIX, TRUST = matched.METHODS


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


def total(left, right):
    return None if left is None or right is None else left + right


def candidate_counts(method, report):
    original_verified = report.get("verified_modes")
    original_candidates = report.get("original_candidates")
    if method == ORIGINAL and original_verified == MODE_COUNT:
        # The reviewed runner records verification, so three verified imply three returned.
        original_candidates = MODE_COUNT
    trust_candidates = report.get("trust_candidates") if method == TRUST else 0
    trust_verified = report.get("trust_verified_modes") if method == TRUST else 0
    return dict(original_candidates=original_candidates, trust_candidates=trust_candidates,
                original_verified=original_verified, trust_verified=trust_verified,
                total_candidates=total(original_candidates, trust_candidates),
                total_verified=total(original_verified, trust_verified),
                seed_evaluations=report.get("seed_evaluations"))


def verify_trial(row, step, archive, param, incumbent):
    key = " ".join(row[field] for field in (*GROUP_FIELDS, "method"))
    check(all(row[field] == str(step[field]) for field in matched.PLAN_FIELDS), f"{key} stage identity differs")
    report = step["report"]
    check(row["status"] == report["status"], f"{key} status differs")
    check(row["git_commit"] == REVISION and row["git_dirty"] == "False", f"{key} source checkout differs")
    for field in matched.METRIC_FIELDS:
        value = report.get(field)
        check(row[field] == ("" if value is None else str(value)), f"{key} stage metric {field} differs")
    source = report.get("seed_source", "original" if report.get("lift_seed_objective") is not None else "")
    check(row["seed_source"] == source, f"{key} selected seed source differs")

    with np.load(archive / row["positions_file"], allow_pickle=False) as saved:
        x, saved_score = saved["x"], float(saved["objective"])
    violation = param.violation(x)
    objective = param.objective(x)
    check(violation == 0., f"{key} returned point is infeasible")
    check(isfinite(objective) and objective == saved_score == float(row["retained_objective"]),
          f"{key} course score differs")
    check(incumbent == float(row["incumbent_objective"]) and objective <= incumbent,
          f"{key} incumbent differs or retained objective increased")
    check(float(row["gain_pct"]) == reduction(incumbent, objective), f"{key} gain differs")
    if "incumbent_objective" in report:
        check(report["incumbent_objective"] == incumbent and report["retained_objective"] == objective,
              f"{key} stage official scores differ")

    window, elapsed = (float(row[field]) for field in ("escape_budget_s", "runtime_s"))
    check(str(elapsed <= window) == row["on_time"], f"{key} deadline flag differs")
    if "cap_s" in report:
        check(isclose(report["entry_s"] + report["cap_s"], window, rel_tol=0., abs_tol=1e-9),
              f"{key} absolute escape cutoff differs")
    curvature_cap = matched.short.CURVATURE_CAP_S if row["run"] == "short" else CURVATURE_CAP_S
    curvature = report.get("curvature_s")
    overrun = None if curvature is None else max(0., curvature - curvature_cap)
    return dict(**{field: row[field] for field in matched.PLAN_FIELDS}, status=row["status"], seed_source=source,
                **candidate_counts(row["method"], report), seed_selection_stop=report.get("seed_selection_stop"),
                original_curvature_stop=report.get("curvature_stop"), trust_stop=report.get("trust_stop"),
                nominal_curvature_cap_s=curvature_cap, curvature_s=curvature, curvature_overrun_s=overrun,
                trust_s=report.get("trust_s"), trust_analysis_s=report.get("trust_analysis_s"),
                lift_s=report.get("lift_s"), lift_evaluations=report.get("lift_evaluations"),
                validation_s=report.get("validation_s"), runtime_s=elapsed, escape_slack_s=window - elapsed,
                raw_violation=violation, retained_objective=objective)


def paired_row(arms, incumbent):
    original, six, trust = (arms[method] for method in matched.METHODS)
    base, broader, weighted = (row["retained_objective"] for row in (original, six, trust))
    count_fields = ("total_candidates", "total_verified", "seed_evaluations")
    six_counts = tuple(six[field] for field in count_fields)
    trust_counts = tuple(trust[field] for field in count_fields)
    return dict(**{field: original[field] for field in GROUP_FIELDS}, escape_budget_s=original["escape_budget_s"],
                all_on_time=all(row["escape_slack_s"] >= 0. for row in arms.values()),
                trust_seed_source=trust["seed_source"],
                expanded_counts_match=six_counts == trust_counts and None not in six_counts,
                both_ranked_six=six_counts == trust_counts == (6, 6, 6),
                six_seed_scores=six["seed_evaluations"], trust_seed_scores=trust["seed_evaluations"],
                incumbent_objective=incumbent, original_objective=base, six_unweighted_objective=broader,
                trust_guided_objective=weighted, original_gain_pct=reduction(incumbent, base),
                six_unweighted_gain_pct=reduction(incumbent, broader), trust_guided_gain_pct=reduction(incumbent, weighted),
                six_vs_original_pct=reduction(base, broader), trust_vs_six_pct=reduction(broader, weighted),
                trust_vs_original_pct=reduction(base, weighted), six_vs_original_outcome=outcome(broader, base),
                trust_vs_six_outcome=outcome(weighted, broader), trust_vs_original_outcome=outcome(weighted, base))


def analyze(archive, output, incumbents):
    plan = read_csv(archive / "plan.csv")
    rows = read_csv(archive / "trials.csv")
    with (archive / "stages.jsonl").open(encoding="utf-8") as stream:
        stages = [json.loads(line) for line in stream]
    expected = [
        {key: str(value) for key, value in trial.items()}
        for trial in matched.trial_plan(matched.INSTANCES, matched.WINDOWS, 3)
    ]
    check(plan == expected, "Saved plan differs from the reviewed balanced order")
    check(len({row["positions_file"] for row in rows}) == len(rows), "Repeated return archive path")

    cases = {}
    for name in matched.INSTANCES:
        param = problem.load(COURSE / "public" / f"{name}.npz")
        with np.load(incumbents / f"{name}.npz", allow_pickle=False) as saved:
            incumbent, score = saved["x"], float(saved["objective"])
        check(param.violation(incumbent) == 0. and param.objective(incumbent) == score,
              f"{name} saved incumbent failed course validation")
        cases[name] = param, score

    groups = defaultdict(dict)
    timings = []
    for row, step, planned in zip(rows, stages, plan, strict=True):
        check({field: row[field] for field in matched.PLAN_FIELDS} == planned, "Trial order differs from plan")
        param, incumbent = cases[row["instance"]]
        timing = verify_trial(row, step, archive, param, incumbent)
        timings.append(timing)
        groups[tuple(row[field] for field in GROUP_FIELDS)][row["method"]] = timing

    paired = [paired_row(arms, cases[name][1]) for (name, _, _), arms in groups.items()]
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "paired-results.csv", paired)
    write_csv(output / "candidate-timings.csv", timings)
    print(f"Source {REVISION} with a clean checkout in all {len(rows)} rows")
    print(f"Reviewed order and budgets reproduced in {len(groups)} matched groups")
    print(f"Exact course rescoring and zero raw violation for {len(cases)} incumbents and {len(rows)} returns")
    print(f"On-time arms {sum(row['escape_slack_s'] >= 0. for row in timings)}/{len(rows)}, "
          f"minimum escape margin {min(row['escape_slack_s'] for row in timings):.9f} s")
    print("Arm statuses", dict(Counter(row["status"] for row in timings)))
    overruns = [row["curvature_overrun_s"] for row in timings if row["curvature_overrun_s"]]
    print(f"Measured nominal curvature cap overruns {len(overruns)}/{len(rows)}, maximum {max(overruns, default=0.):.9f} s")
    for run in matched.WINDOWS:
        cases_at_budget = [row for row in paired if row["run"] == run]
        trust_arms = [row for row in timings if row["run"] == run and row["method"] == TRUST]
        print(f"{run} both ranked six {sum(row['both_ranked_six'] for row in cases_at_budget)}/{len(cases_at_budget)}")
        print(f"{run} mixed-arm seed sources", dict(Counter(row["seed_source"] for row in trust_arms)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--incumbents", type=Path, default=matched.INCUMBENTS)
    args = parser.parse_args()
    analyze(args.archive, args.output, args.incumbents)


if __name__ == "__main__":
    main()
