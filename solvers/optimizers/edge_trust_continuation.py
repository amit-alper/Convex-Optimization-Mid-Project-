"""Escape from a planar incumbent by gradually restoring suspicious edges."""

from time import perf_counter

import numpy as np

from core.budget import Budget, SubBudget
from core.planar import FINAL_RESERVE_S, PlanarModel
from core.trust import edge_trust
from core.weighted import WeightedModel
from .lbfgsb import lbfgsb


# Absolute fractions of the available escape window at the end of each stage.
SCHEDULE = ((1.0, 0.15), (0.5, 0.30), (0.0, 1.0))


def _optimize_stage(model, x, stage, details, *, fused):
    started = perf_counter()
    cutoff = stage.deadline - FINAL_RESERVE_S
    if started >= cutoff:
        details["status"] = "setup-cutoff"
        return x
    # Each call starts a fresh L-BFGS-B history. Its budget owns only this stage's scores.
    local = Budget(model, cutoff - started, frac=1., t0=started)
    lbfgsb(model, x, local, fused=fused)
    candidate = local.best_x
    if candidate is None:
        details["status"] = "no-candidate"
        return x
    if details["alpha"] > 0:
        details["surrogate_objective"] = local.best_f

    validating = perf_counter()
    try:
        if stage.expired():
            details["status"] = "validation-cutoff"
            return x
        violation = model.param.violation(candidate)
        if stage.expired():
            details["status"] = "validation-cutoff"
            return x
        if violation != 0.:
            details["status"] = "infeasible"
            return x
        value = model.param.objective(candidate)
        evaluated_at = perf_counter()
        if evaluated_at >= stage.deadline:
            details["status"] = "validation-cutoff"
            return x
        if not np.isfinite(value):
            details["status"] = "invalid-score"
            return x
        stage.offer_scored(candidate, value, f"trust alpha={details['alpha']:g}", evaluated_at=evaluated_at)
        details.update(status="validated", official_objective=value)
        return candidate
    finally:
        details["validation_s"] = perf_counter() - validating


def edge_trust_continuation(budget, report, *, fused=False):
    """Run the schedule on a fresh escape budget inheriting a validated planar incumbent.

    All deadlines are relative to the start of that budget. Update its official incumbent
    after each successful validation and warm-start from the latest on-time stage endpoint.
    """
    param = budget.model.param
    report.update(stages=[], retained_objective=budget.best_f)
    if budget.best_x is None or param.q != 2:
        report["status"] = "no-planar-incumbent"
        return budget.best_x
    if budget.expired(margin=FINAL_RESERVE_S):
        report["status"] = "insufficient-time"
        return budget.best_x

    incumbent_score = budget.best_f
    current = budget.best_x
    started = budget.t0
    window = budget.deadline - started
    trust = None
    # Trust computation can use time from the weighted stages on the same clock.
    trust_cutoff = started + SCHEDULE[1][1] * window - FINAL_RESERVE_S
    trust_started = perf_counter()
    report["trust_status"] = "insufficient-time"
    if trust_started < trust_cutoff:
        report["trust_status"] = "trust-cutoff"
        try:
            weights = edge_trust(param)
            if perf_counter() < trust_cutoff:
                if weights.shape != (len(param.edges),) or not np.all(np.isfinite(weights) & (weights > 0.)):
                    raise ValueError("expected one finite positive trust weight per edge")
                if perf_counter() < trust_cutoff:
                    trust = weights
                    report["trust_status"] = "computed"
        except Exception as error:
            report.update(trust_status="trust-error", trust_error=f"{type(error).__name__}: {error}")
    report["trust_s"] = perf_counter() - trust_started

    for alpha, fraction in SCHEDULE:
        stage = SubBudget(budget, started + fraction * window)
        stage_started = perf_counter()
        details = dict(alpha=alpha, cutoff_s=stage.deadline - started,
                       surrogate_objective=None, official_objective=None)
        report["stages"].append(details)
        try:
            if stage.expired(margin=FINAL_RESERVE_S):
                details["status"] = "insufficient-time"
            elif alpha > 0. and trust is None:
                details["status"] = "no-trust"
            else:
                model = WeightedModel(param, trust ** alpha) if alpha > 0. else PlanarModel(param)
                current = _optimize_stage(model, current, stage, details, fused=fused)
        except Exception as error:
            details.update(status="stage-error", error=f"{type(error).__name__}: {error}")
        finally:
            details["runtime_s"] = perf_counter() - stage_started

    report.update(status="improved" if budget.best_f < incumbent_score else "kept-incumbent",
                  retained_objective=budget.best_f)
    return budget.best_x
