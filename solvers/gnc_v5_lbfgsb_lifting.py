"""gnc_v5 with reviewed L-BFGS-B and optional lifting on long Huber runs."""

from functools import partial
from time import perf_counter

from gnc_v5_lbfgsb import run as run_lbfgsb
from optimizers.dimension_lifting import prepare_lift, score_before
from optimizers.height_recovery import FINAL_RESERVE_S, PlanarModel, PlanarStageBudget, recover_planar


LONG_BUDGET_S = 20.0
LIFT_CAP_S = 10.0
MIN_REMAINING_S = 2.0


def finish_planar_escape(model, budget, report, escape, *, cap_s, min_remaining_s, tag):
    """Time an escape from the upstream incumbent and validate its best planar offer.

    Use cap_s=None to inherit the budget deadline and min_remaining_s=None when
    the caller has already checked eligibility.
    """
    started = perf_counter()
    remaining = budget.deadline - started
    report.update(entry_s=started - budget.t0, remaining_s=remaining)
    if min_remaining_s is not None and remaining < min_remaining_s:
        report["status"] = "insufficient-time"
        return

    cap = budget.deadline if cap_s is None else min(budget.deadline, started + cap_s)
    deadline = cap - FINAL_RESERVE_S
    report["cap_s"] = cap - started
    incumbent = budget.best_x
    try:
        if started >= deadline:
            report["status"] = "setup-cutoff"
            return
        planar = PlanarModel(model.param)
        scored = score_before(planar.objective, incumbent, deadline)
        if scored is None:
            report["status"] = "setup-cutoff"
            return
        incumbent_score, evaluated_at = scored
        report.update(incumbent_objective=incumbent_score, retained_objective=incumbent_score,
                      setup_s=perf_counter() - started)
        if budget.record is not None:
            budget.offer_scored(incumbent, budget.best_f, f"{tag} incumbent", force_record=True)
        local = PlanarStageBudget(planar, deadline - started, frac=1., t0=started)
        local.offer_scored(incumbent, incumbent_score, "incumbent", evaluated_at=evaluated_at)
        if local.best_x is None:
            report["status"] = "invalid-incumbent-score"
            return
        if not escape(planar, local, deadline, report):
            return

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
            if value < incumbent_score and value < budget.best_f:
                budget.offer_scored(local.best_x, value, f"{tag} recovery", evaluated_at=evaluated_at)
                report.update(status="improved", retained_objective=value)
            else:
                report["status"] = "kept-incumbent"
        finally:
            report["validation_s"] = perf_counter() - validating
    finally:
        report["elapsed_s"] = perf_counter() - started


def lifting_recorder(budget, attempt):
    recorder = getattr(budget, "record", None)
    record = getattr(type(recorder), "record_lifting", None)
    if record is None:
        return None

    def snapshot(x, stage):
        record(recorder, x, elapsed_s=budget.elapsed(), stage=stage, attempt=attempt)

    return snapshot


def finish_lifting(model, budget, report, *, polish=None, prepare=None, recover=None,
                   cap_s=LIFT_CAP_S, min_remaining_s=MIN_REMAINING_S, attempt=1):
    prepare = prepare_lift if prepare is None else prepare
    recover = recover_planar if recover is None else recover
    report["status"] = "lifting-error"
    snapshot = lifting_recorder(budget, attempt)
    tracing = {} if snapshot is None else {"snapshot": snapshot}

    def escape(planar, local, deadline, details):
        if snapshot is not None:
            snapshot(local.best_x, "Curvature analysis")
        _, lifted = prepare(planar, local.best_x, local.best_f, deadline, details, **tracing)
        if lifted is None:
            details["status"] = details["lift_stop"]
            return False
        details["recovery"] = recover(planar, lifted, local, deadline, gradual=True, polish=polish, **tracing)
        return True

    finish_planar_escape(model, budget, report, escape, cap_s=cap_s,
                         min_remaining_s=min_remaining_s, tag="lift")
    if snapshot is not None:
        snapshot(budget.best_x, f"Retained planar point ({report['status']})")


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
