"""Time a recovery trial using the shared height-continuation implementation."""

from time import perf_counter

import problem
from core.budget import Budget
from optimizers.dimension_lifting import score_before
from optimizers.height_recovery import FINAL_RESERVE_S, PlanarModel, peak_height, recover_planar


def run_trial(param, incumbent, lifted, method, limit, *, preparation_s=0., model=None,
              incumbent_score=None):
    """Time recovery from an inherited planar incumbent with an optional validated score."""
    started = perf_counter()
    model = PlanarModel(param) if model is None else model
    start_score = model.objective(incumbent) if incumbent_score is None else incumbent_score
    budget = Budget(model, limit, frac=1.0, t0=started - preparation_s, incumbent=(incumbent, start_score))
    deadline = budget.deadline - FINAL_RESERVE_S
    scored_lift = score_before(model.objective, lifted, deadline)
    lifted_score = scored_lift[0] if scored_lift is not None else None
    height = peak_height(lifted)
    stages = recover_planar(model, lifted, budget, deadline, gradual=method == "gradual" and scored_lift is not None)
    final = stages[-1]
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
