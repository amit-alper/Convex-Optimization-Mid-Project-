"""Experimental 5-second GNC solver with a reserved short dimension-lifting escape."""

import sys
from pathlib import Path

if str(Path(__file__).resolve().parents[1]) not in sys.path:  # solvers/, so the course runner can run this file
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from functools import partial

from final.lbfgsb_polish import run as run_lbfgsb
from final.lifting import finish_lifting
from optimizers.dimension_lifting import prepare_lift
from optimizers.height_recovery import FINAL_RESERVE_S
from optimizers.lbfgsb import lbfgsb


OFFICIAL_BUDGET_S = 5.0
ESCAPE_BUDGET_S = 1.5
CURVATURE_CAP_S = 0.10
LIFT_SHARE = 0.45


def polish_planar(model, x, budget):
    """Use the reviewed fused evaluator for this planar solve."""
    return lbfgsb(model, x, budget, fused=True)


def finish_short_lifting(model, budget, report, *, polish=None):
    prepare = partial(prepare_lift, curvature_cap_s=CURVATURE_CAP_S, lift_share=LIFT_SHARE)
    finish_lifting(model, budget, report, polish=polish_planar if polish is None else polish, prepare=prepare,
                   cap_s=ESCAPE_BUDGET_S, min_remaining_s=FINAL_RESERVE_S)


def run_upstream(param, *, finish=None, record=None, verbose=False, polish=None, wrap_recipe=None):
    """Run the reviewed upstream recipe with the short escape reservation."""
    return run_lbfgsb(param, OFFICIAL_BUDGET_S, record=record, verbose=verbose, finish=finish,
                      polish=polish_planar if polish is None else polish, wrap_recipe=wrap_recipe,
                      reserve_s=ESCAPE_BUDGET_S)


def run(param, max_time, *, record=None, verbose=False, polish=None, wrap_recipe=None):
    report = {}
    if max_time != OFFICIAL_BUDGET_S:
        report["status"] = "unsupported-budget"
    elif param.loss != "huber" or param.q != 2:
        report["status"] = "unsupported-instance"
    if report:
        x, budget = run_lbfgsb(param, max_time, record=record, verbose=verbose, polish=polish,
                               wrap_recipe=wrap_recipe)
    else:
        report["status"] = "no-incumbent"
        finish = partial(finish_short_lifting, report=report, polish=polish)
        x, budget = run_upstream(param, finish=finish, record=record, verbose=verbose, polish=polish,
                                 wrap_recipe=wrap_recipe)
    if budget is not None:
        budget.lifting_report = report
    return x, budget


def solve(param, max_time, *, record=None):
    return run(param, max_time, record=record)[0]


def solver(param, max_time):
    return solve(param, max_time)
