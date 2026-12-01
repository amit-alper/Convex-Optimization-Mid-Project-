"""Recover a planar solution from a lifted position by tightening height bounds."""

from time import perf_counter

import numpy as np

import problem
from core.budget import Budget
from optimizers.lbfgsb import lbfgsb

from experiments.dimension_lifting.benchmark import FINAL_RESERVE_S, PlanarModel, PlanarStageBudget
from experiments.dimension_lifting.lift import optimize_lifted, score_before


def peak_height(positions):
    return float(np.max(np.abs(positions[:, 2]), initial=0.0))


def rescale_heights(positions, bound):
    """Scale all heights together to fit the cap, preserving the planar coordinates."""
    scaled = positions.copy()
    peak = peak_height(scaled)
    if peak > bound:
        scaled[:, 2] *= bound / peak
        # Guard against multiplication rounding one ulp past the new height bounds.
        np.clip(scaled[:, 2], -bound, bound, out=scaled[:, 2])
    return scaled


def positive_stage(model, positions, bound, label, deadline):
    started = perf_counter()
    result, seed_score, score, evaluations = positions, None, None, 0
    seed_height = None
    stop = "rescaled seed reached deadline"
    if started < deadline:
        seed = rescale_heights(positions, bound)
        scored = score_before(model.objective, seed, deadline)
        if scored is not None:
            seed_score, _ = scored
            seed_height = peak_height(seed)
            result, score, evaluations, stop = optimize_lifted(model, seed, seed_score, deadline, height_limit=bound)
    return result, dict(stage=label, height_bound=bound, incoming_peak_height=peak_height(positions),
                        seed_peak_height=seed_height,
                        final_peak_height=peak_height(result) if score is not None else None,
                        seed_objective=seed_score, objective=score, runtime_s=perf_counter() - started,
                        evaluations=evaluations, stop=stop)


def zero_stage(model, positions, budget, deadline):
    started = perf_counter()
    seed_score = score = None
    stop = "zero-height initialization reached deadline"
    if started < deadline:
        planar = positions[:, :2].copy()
        scored = score_before(model.objective, planar, deadline)
        if scored is not None:
            seed_score, evaluated_at = scored
            local = PlanarStageBudget(model, deadline - started, frac=1.0, t0=started)
            local.offer_scored(planar, seed_score, "zero seed", evaluated_at=evaluated_at)
            lbfgsb(model, planar, local)
            elapsed, tag, score = min(local.log, key=lambda entry: entry[2])
            if score < budget.best_f:
                budget.offer_scored(local.best_x, score, tag, evaluated_at=started + elapsed)
            stop = "planar L-BFGS-B returned"
    return dict(stage="zero", height_bound=0., incoming_peak_height=peak_height(positions),
                seed_peak_height=0., final_peak_height=0., seed_objective=seed_score, objective=score,
                runtime_s=perf_counter() - started, evaluations=None, stop=stop)


def run_trial(param, incumbent, lifted, method, limit, *, preparation_s=0., model=None):
    started = perf_counter()
    model = PlanarModel(param) if model is None else model
    budget = Budget(model, limit, frac=1.0, t0=started - preparation_s)
    deadline = budget.deadline - FINAL_RESERVE_S
    start_score = model.objective(incumbent)
    budget.offer_scored(incumbent, start_score, "incumbent")
    scored_lift = score_before(model.objective, lifted, deadline)
    lifted_score = scored_lift[0] if scored_lift is not None else None
    height = peak_height(lifted)
    stages = []
    current = lifted
    if method == "gradual" and height > 0 and scored_lift is not None:
        # Use absolute cutoffs so that the final 60% is reserved for the zero-height solve.
        schedule_start = perf_counter()
        window = max(0., deadline - schedule_start)
        for label, bound, fraction in (("h/2", height / 2, .20), ("h/8", height / 8, .40)):
            cutoff = schedule_start + window * fraction
            if perf_counter() >= cutoff:
                break
            current, report = positive_stage(model, current, bound, label, cutoff)
            stages.append(report)
    final = zero_stage(model, current, budget, deadline)
    stages.append(final)
    if param.violation(budget.best_x) != 0 or problem.objective(budget.best_x, param) != budget.best_f:
        raise RuntimeError("The retained result failed the course feasibility or score check")
    runtime = budget.elapsed()
    summary = dict(method=method, budget_s=limit, incumbent_objective=start_score, lifted_objective=lifted_score,
                   lifted_peak_height=height, preparation_s=preparation_s, zero_seed_objective=final["seed_objective"],
                   polished_objective=final["objective"], final_objective=budget.best_f,
                   gain_pct=100 * (start_score - budget.best_f) / start_score if start_score else 0.,
                   winner=budget.best_tag,
                   recovery_s=runtime - preparation_s, runtime_s=runtime, on_time=runtime <= limit)
    return budget.best_x, summary, stages
