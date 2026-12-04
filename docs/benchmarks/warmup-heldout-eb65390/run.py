"""Run the three frozen warm-up arms on the six held-out public Huber cases."""

import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path.cwd()))
from experiments.team_integration import benchmark_initializer as bench
from experiments.team_integration import benchmark_trust_early as development
from pipelines.paths import COURSE


INSTANCES = ("B_2.npz", "B_3.npz", "C_2.npz", "C_3.npz", "D_2.npz", "D_3.npz")
LABELS = ("reviewed", "trusted_squared", "huber")
SOLVERS = dict(development.ARMS)
ARMS = tuple((label, SOLVERS[label]) for label in LABELS)


def remaining_trials(plan, completed_file):
    fields = bench.BALANCED_PLAN_FIELDS
    with completed_file.open(encoding="utf-8", newline="") as stream:
        completed = [{field: row[field] for field in fields} for row in csv.DictReader(stream)]
    expected = [{field: str(row[field]) for field in fields} for row in plan[:len(completed)]]
    if completed != expected:
        raise ValueError("Completed trials must be an exact prefix of the planned execution order")
    return plan[len(completed):]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "course"))
    parser.add_argument("--output", type=Path, help="new result CSV in course mode")
    parser.add_argument("--resume-after", type=Path, help="result CSV containing the completed prefix")
    args = parser.parse_args()

    limits = json.loads((COURSE / "package.json").read_text(encoding="utf-8"))["runs"]
    plan = list(bench.balanced_trial_plan(limits, instances=INSTANCES, arms=ARMS))
    if args.mode == "plan":
        writer = csv.DictWriter(sys.stdout, fieldnames=bench.BALANCED_PLAN_FIELDS)
        writer.writeheader()
        writer.writerows(plan)
        return
    if args.output is None:
        parser.error("--output is required in course mode")
    if args.resume_after is not None:
        plan = remaining_trials(plan, args.resume_after)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    checkout = bench.git_metadata()
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        bench.benchmark(plan, "course", stream, checkout, plan_fields=bench.BALANCED_PLAN_FIELDS)


if __name__ == "__main__":
    main()
