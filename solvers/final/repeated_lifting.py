"""Opt-in long-budget solver with at most one repeat of the reviewed lift."""

import sys
from pathlib import Path

if str(Path(__file__).resolve().parents[1]) not in sys.path:  # solvers/, so the course runner can run this file
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from final.lifting import MIN_REMAINING_S, finish_lifting, lifting_recorder
from final.lifting import run as run_integrated


def finish_second_lift(model, budget, first, second, *, polish=None):
    """Try the reviewed lift from the first attempt's retained point."""
    remaining = budget.remaining()
    second["remaining_s"] = remaining
    if first.get("status") != "improved":
        second["status"] = "first-lift-not-improved"
        return
    if remaining < MIN_REMAINING_S:
        second["status"] = "insufficient-time"
        return
    finish_lifting(model, budget, second, polish=polish, attempt=2)


def finish_repeated_lifting(model, budget, report, *, polish=None):
    finish_lifting(model, budget, report, polish=polish)
    second = report["second_attempt"] = {}
    finish_second_lift(model, budget, report, second, polish=polish)
    if "entry_s" not in second:
        snapshot = lifting_recorder(budget, 2)
        if snapshot is not None:
            snapshot(budget.best_x, f"Attempt skipped ({second['status']})")


def run(param, max_time, *, record=None, verbose=False, polish=None, wrap_recipe=None):
    return run_integrated(param, max_time, record=record, verbose=verbose, polish=polish,
                          wrap_recipe=wrap_recipe, lift_finish=finish_repeated_lifting)


def solve(param, max_time, *, record=None):
    return run(param, max_time, record=record)[0]


def solver(param, max_time):
    return solve(param, max_time)
