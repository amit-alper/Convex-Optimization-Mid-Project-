"""Validate the reviewed 150-trial schedule and summarize the official measurements."""

import argparse
from collections import Counter, defaultdict
import csv
from itertools import groupby, product
from math import isfinite
from pathlib import Path
from statistics import median


REVISION = "f8232d35560cede7387d3bff8cb81e36ed5b6658"
INSTANCES = ("B_1.npz", "C_1.npz", "D_1.npz")
BUDGETS = {"short": 5., "long": 20.}
SOLVERS = {
    "reviewed": "gnc_v5_lbfgsb_combined_lifting",
    "trusted_squared": "gnc_v5_lbfgsb_trusted_warmup",
    "huber": "gnc_v5_lbfgsb_huber_warmup",
    "trust_early": "gnc_v5_lbfgsb_trust_early",
    "trust_early_with_initializer": "gnc_v5_lbfgsb_trust_early_with_initializer",
}
COMPARISONS = (
    *((arm, "reviewed") for arm in SOLVERS if arm != "reviewed"),
    ("trusted_squared", "huber"),
    ("trust_early", "trusted_squared"),
    ("trust_early_with_initializer", "trust_early"),
)
PLAN_FIELDS = ("instance", "run", "budget_s", "repeat", "order", "arm", "solver", "seed")
CASE_FIELDS = ("instance", "run", "budget_s")
TIE = 1e-4  # course_package/common/points.py
FEASIBILITY_TOLERANCE = 1e-8  # course_package/problem.py
RETURN_STATUSES = {"ok", "late", "invalid"}
FAILURE_STATUSES = {"timeout", "startup-timeout", "error", "crashed"}


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def group(rows, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in fields)].append(row)
    return groups


def score(row):
    return float(row["objective"]) if row["status"] == "ok" and row["objective"] else None


def on_time(row):
    return (row["status"] in RETURN_STATUSES and bool(row["runtime_s"])
            and float(row["runtime_s"]) <= float(row["budget_s"]))


def validate(plan, rows):
    assert len(plan) == len(rows) == 150, "The complete primary pass is required"
    assert [{key: row[key] for key in PLAN_FIELDS} for row in rows] == plan, "Execution order differs from plan"
    positions = [str(index) for index in range(1, 6)]
    expected = Counter(product(INSTANCES, BUDGETS, SOLVERS, positions))
    for field in ("repeat", "order"):
        actual = Counter((row["instance"], row["run"], row["arm"], row[field]) for row in rows)
        assert actual == expected, field
    blocks = groupby(rows, key=lambda row: (row["repeat"], row["instance"], row["run"]))
    for (identity, block), expected_block in zip(blocks, product(positions, INSTANCES, BUDGETS), strict=True):
        assert identity == expected_block and [row["order"] for row in block] == positions, identity
    for row in rows:
        assert float(row["budget_s"]) == BUDGETS[row["run"]] and row["seed"] == "0", row
        assert row["git_commit"] == REVISION and row["git_dirty"] == "False", row
        assert row["solver"] == SOLVERS[row["arm"]], row
        status = row["status"]
        assert status in RETURN_STATUSES | FAILURE_STATUSES, row
        if status in RETURN_STATUSES:
            assert row["runtime_s"] and isfinite(float(row["runtime_s"])), row
            assert on_time(row) == (status != "late"), row
        if row["violation"]:
            assert row["feasible"] == str(float(row["violation"]) <= FEASIBILITY_TOLERANCE), row
        else:
            assert not row["feasible"], row
        if status == "ok":
            value = score(row)
            assert value is not None and isfinite(value), row
        else:
            assert not row["objective"], row


def compare(candidate, control):
    value, baseline = score(candidate), score(control)
    if value is None and baseline is None:
        outcome = "both-invalid"
    elif value is None:
        outcome = "loss"
    elif baseline is None:
        outcome = "win"
    elif abs(value - baseline) <= TIE * max(abs(value), abs(baseline)):
        outcome = "tie"
    else:
        outcome = "win" if value < baseline else "loss"
    gain = 100 * (baseline - value) / baseline if value is not None and baseline not in (None, 0.) else None
    return dict(**{field: candidate[field] for field in (*CASE_FIELDS, "repeat")},
                candidate=candidate["arm"], control=control["arm"],
                candidate_order=candidate["order"], control_order=control["order"],
                candidate_status=candidate["status"], control_status=control["status"],
                candidate_objective=value, control_objective=baseline,
                improvement_pct=gain, outcome=outcome)


def paired_rows(rows):
    for block in group(rows, (*CASE_FIELDS, "repeat")).values():
        arms = {row["arm"]: row for row in block}
        for candidate, control in COMPARISONS:
            yield compare(arms[candidate], arms[control])


def spread(values, name):
    return {f"{name}_{stat}": fun(values) if values else None
            for stat, fun in (("median", median), ("min", min), ("max", max))}


def summarize_pairs(pairs):
    for scope, fields in (("case", CASE_FIELDS), ("budget", ("run", "budget_s")), ("overall", ())):
        keys = (*fields, "candidate", "control")
        for key, block in group(pairs, keys).items():
            identity = dict.fromkeys(CASE_FIELDS)
            identity.update(zip(keys, key, strict=True))
            counts = Counter(row["outcome"] for row in block)
            gains = [row["improvement_pct"] for row in block if row["improvement_pct"] is not None]
            yield dict(scope=scope, **identity, pairs=len(block), wins=counts["win"], ties=counts["tie"],
                       losses=counts["loss"], both_invalid=counts["both-invalid"],
                       **spread(gains, "improvement_pct"))


def summarize_trials(rows, fields, *, include_objectives=False):
    for identity, block in group(rows, fields).items():
        scores = [value for row in block if (value := score(row)) is not None]
        returned = [row for row in block if row["status"] in RETURN_STATUSES]
        times = [float(row["runtime_s"]) for row in returned]
        violations = [float(row["violation"]) for row in returned if row["violation"]]
        slack = [float(row["budget_s"]) - float(row["runtime_s"]) for row in returned]
        metrics = dict(**dict(zip(fields, identity, strict=True)), trials=len(block), scored=len(scores),
                       feasible=sum(row["feasible"] == "True" for row in block),
                       on_time=sum(map(on_time, block)), worst_violation=max(violations, default=None),
                       minimum_deadline_slack_s=min(slack, default=None), **spread(times, "runtime_s"))
        if include_objectives:
            metrics.update(spread(scores, "objective"))
        yield metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path, help="directory for new summary CSVs")
    args = parser.parse_args()
    rows = read_csv(args.source / "course.csv")
    validate(read_csv(args.source / "plan.csv"), rows)
    output = args.output or args.source
    output.mkdir(parents=True, exist_ok=True)
    pairs = list(paired_rows(rows))
    write_csv(output / "per-case.csv", list(summarize_trials(rows, (*CASE_FIELDS, "arm"), include_objectives=True)))
    write_csv(output / "resources.csv", list(summarize_trials(rows, ("run", "budget_s", "arm"))))
    write_csv(output / "paired-trials.csv", pairs)
    write_csv(output / "paired-summary.csv", list(summarize_pairs(pairs)))
    print(f"Verified {len(rows)} scheduled trials, {len(pairs)} matched comparisons and "
          f"{sum(map(on_time, rows))} on-time returns.")


if __name__ == "__main__":
    main()
