"""gnc_v5 with reviewed L-BFGS-B and optional lifting on long Huber runs."""

from functools import partial
from time import perf_counter

from core.budget import Budget
from gnc_v5_lbfgsb import run as run_lbfgsb
from optimizers.dimension_lifting import prepare_lift, score_before
from optimizers.height_recovery import FINAL_RESERVE_S, PlanarModel, recover_planar


LONG_BUDGET_S = 20.0
LIFT_CAP_S = 10.0
MIN_REMAINING_S = 2.0


def finish_lifting(model, budget, report, *, polish=None, prepare=None, recover=None):
    started = perf_counter()
    remaining = budget.deadline - started
    report.update(entry_s=started - budget.t0, remaining_s=remaining)
    if remaining < MIN_REMAINING_S:
        report["status"] = "insufficient-time"
        return

    cap = min(budget.deadline, started + LIFT_CAP_S)
    deadline = cap - FINAL_RESERVE_S
    report.update(status="lifting-error", cap_s=cap - started)
    incumbent = budget.best_x
    try:
        planar = PlanarModel(model.param)
        scored = score_before(planar.objective, incumbent, deadline)
        if scored is None:
            report["status"] = "setup-cutoff"
            return
        incumbent_score, evaluated_at = scored
        report.update(incumbent_objective=incumbent_score, setup_s=perf_counter() - started)
        if budget.record is not None:
            budget.offer_scored(incumbent, budget.best_f, "lift incumbent", force_record=True)
        local = Budget(planar, cap - started, frac=1., t0=started)
        local.offer_scored(incumbent, incumbent_score, "incumbent", evaluated_at=evaluated_at)

        prepare = prepare_lift if prepare is None else prepare
        _, lifted = prepare(planar, incumbent, incumbent_score, deadline, report)
        if lifted is None:
            report["status"] = report["lift_stop"]
            return
        recover = recover_planar if recover is None else recover
        report["recovery"] = recover(planar, lifted, local, deadline, gradual=True, polish=polish)

        validating = perf_counter()
        try:
            if validating >= cap:
                report["status"] = "validation-cutoff"
                return
            if planar.param.violation(local.best_x) != 0:
                report["status"] = "infeasible-recovery"
                return
            scored = score_before(planar.objective, local.best_x, cap)
            if scored is None:
                report["status"] = "validation-cutoff"
                return
            value, evaluated_at = scored
            report["retained_objective"] = incumbent_score
            if value < incumbent_score and value < budget.best_f:
                budget.offer_scored(local.best_x, value, "lift recovery", evaluated_at=evaluated_at)
                report.update(status="improved", retained_objective=value)
            else:
                report["status"] = "kept-incumbent"
        finally:
            report["validation_s"] = perf_counter() - validating
    finally:
        report["elapsed_s"] = perf_counter() - started


def run(param, max_time, *, record=None, verbose=False, lifting=True, polish=None, wrap_recipe=None, lift_finish=None):
    """Run with an optional invocation-local polisher for both planar stages."""
    report = {}
    if not lifting:
        report["status"] = "disabled"
    elif max_time < LONG_BUDGET_S:
        report["status"] = "short-budget"
    elif param.loss != "huber":
        report["status"] = "non-huber"
    finish = None
    if not report:
        report["status"] = "no-incumbent"
        finish = partial(finish_lifting if lift_finish is None else lift_finish, report=report, polish=polish)
    x, budget = run_lbfgsb(param, max_time, record=record, verbose=verbose, finish=finish,
                          polish=polish, wrap_recipe=wrap_recipe)
    if budget is not None:
        budget.lifting_report = report
    return x, budget


def solve(param, max_time, *, record=None, lifting=True, polish=None):
    return run(param, max_time, record=record, lifting=lifting, polish=polish)[0]


def solver(param, max_time):
    return solve(param, max_time)
