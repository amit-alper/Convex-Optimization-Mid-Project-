"""Validate held-out official runs and summarize the warm-up comparisons."""

import argparse
from collections import Counter
from itertools import groupby, product
from math import isfinite
from pathlib import Path
import sys

from run import ARMS, INSTANCES, LABELS


DEVELOPMENT = Path.cwd() / "docs/benchmarks/trust-early-f8232d3"
sys.path.insert(0, str(DEVELOPMENT))
import analyze as dev


REVISION = "eb653900f5e2c7267e1bdba590696ccb57cebe7d"
COMPARISONS = (("trusted_squared", "reviewed"), ("huber", "reviewed"), ("trusted_squared", "huber"))


def validate(plan, rows):
    positions = ("1", "2", "3")
    assert len(plan) == len(rows) == 108, "The complete held-out pass is required"
    assert [{field: row[field] for field in dev.PLAN_FIELDS} for row in rows] == plan, "Actual order differs from plan"
    expected = Counter(product(INSTANCES, dev.BUDGETS, LABELS, positions))
    for field in ("repeat", "order"):
        actual = Counter((row["instance"], row["run"], row["arm"], row[field]) for row in rows)
        assert actual == expected, field
    blocks = groupby(rows, key=lambda row: (row["repeat"], row["instance"], row["run"]))
    for (key, group), expected_key in zip(blocks, product(positions, INSTANCES, dev.BUDGETS), strict=True):
        block = list(group)
        shift = int(key[0]) - 1
        assert key == expected_key and tuple(row["order"] for row in block) == positions, key
        assert tuple(row["arm"] for row in block) == LABELS[shift:] + LABELS[:shift], key

    solvers = dict(ARMS)
    for row in rows:
        assert row["git_commit"] == REVISION and row["git_dirty"] == "False", row
        assert row["solver"] == solvers[row["arm"]] and row["seed"] == "0", row
        assert float(row["budget_s"]) == dev.BUDGETS[row["run"]], row
        status = row["status"]
        assert status in dev.RETURN_STATUSES | dev.FAILURE_STATUSES, row
        if status in dev.RETURN_STATUSES:
            assert row["runtime_s"] and isfinite(float(row["runtime_s"])), row
            assert dev.on_time(row) == (status != "late"), row
        if row["violation"]:
            assert row["feasible"] == str(float(row["violation"]) <= dev.FEASIBILITY_TOLERANCE), row
        else:
            assert not row["feasible"], row
        if status == "ok":
            value = dev.score(row)
            assert value is not None and isfinite(value), row
        else:
            assert not row["objective"], row


def paired_trials(rows):
    for block in dev.group(rows, (*dev.CASE_FIELDS, "repeat")).values():
        arms = {row["arm"]: row for row in block if row["arm"] in LABELS}
        assert len(arms) == len(LABELS)
        for candidate, control in COMPARISONS:
            yield dev.compare(arms[candidate], arms[control])


def summaries(heldout, development):
    cases, budgets = [], []
    fields = ("run", "candidate", "control")
    for dataset, pairs in (("held-out", heldout), ("development", development),
                           ("combined", heldout + development)):
        aggregates = list(dev.summarize_pairs(pairs))
        by_case = [row for row in aggregates if row["scope"] == "case"]
        if dataset != "combined":
            cases.extend(dict(dataset=dataset, **row) for row in by_case)
        case_groups = dev.group(by_case, fields)
        for row in aggregates:
            if row["scope"] != "budget":
                continue
            matching = case_groups[tuple(row[field] for field in fields)]
            gains = [r["improvement_pct_median"] for r in matching if r["improvement_pct_median"] is not None]
            budgets.append(dict(dataset=dataset, **row, instances=len(matching), valid_instance_medians=len(gains),
                                **dev.spread(gains, "instance_median_gain_pct")))
    return cases, budgets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path, help="directory for new summary CSVs")
    args = parser.parse_args()
    heldout = dev.read_csv(args.source / "course.csv")
    validate(dev.read_csv(args.source / "plan.csv"), heldout)
    development = dev.read_csv(DEVELOPMENT / "course.csv")
    dev.validate(dev.read_csv(DEVELOPMENT / "plan.csv"), development)
    assert not set(INSTANCES) & set(dev.INSTANCES)

    trials = list(paired_trials(heldout))
    cases, budgets = summaries(trials, list(paired_trials(development)))
    output = args.output or args.source
    output.mkdir(parents=True, exist_ok=True)
    dev.write_csv(output / "paired-trials.csv", trials)
    dev.write_csv(output / "paired-per-case.csv", cases)
    dev.write_csv(output / "paired-by-budget.csv", budgets)
    dev.write_csv(output / "per-case.csv", list(dev.summarize_trials(
        heldout, (*dev.CASE_FIELDS, "arm"), include_objectives=True,
    )))
    dev.write_csv(output / "resources.csv", list(dev.summarize_trials(heldout, ("run", "budget_s", "arm"))))
    print(f"Verified {len(heldout)} held-out trials, {len(trials)} paired comparisons and "
          f"{sum(map(dev.on_time, heldout))} on-time returns.")


if __name__ == "__main__":
    main()
