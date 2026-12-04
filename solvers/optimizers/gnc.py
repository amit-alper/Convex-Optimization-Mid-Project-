"""Graduated non-convexity (GNC) with the Geman-McClure surrogate (Yang et al., RA-L 2020).

The target loss ignores edges whose residual is far beyond the cutoff c. It is too non-convex to
minimize directly, so we follow the family rho_mu (core.weights.w_geman_mcclure): for large mu it is
almost the squared loss, and at mu = 1 it is Geman-McClure. Starting from a large mu, a few weighted LM
iterations (optimizers/weighted_lm.py) are run at each mu, warm-started, then mu is divided by a factor,
until mu = 1.

Time-aware schedule: GNC, including its final mu = 1 stage, uses at most `time_share` of the time left
when it starts (the rest is for the polish). After each round it measures the time per round and picks
the factor so that mu reaches 1 in time (never slower than `mu_factor`, i.e. at most as many rounds as
the fixed schedule would take; with `mu_factor_min`, it may slow down to that factor to fill the share).

Returns the final point and the final weights (close to 0: the edge is treated as wrong).
"""

from functools import partial
from time import perf_counter

import numpy as np

from problem import project
from core.budget import Budget
from core.derivatives import Model
from core.weights import w_geman_mcclure
from optimizers.weighted_lm import weighted_lm


C_MULT = 2.0      # default cutoff of run_gnc: c = C_MULT * delta


def gnc(model, x, budget, c, mu_factor=1.4, inner_iters=3, final_iters=20, mu_max=1e4, time_share=0.6,
        local=weighted_lm, tag="gnc", mu_factor_min=None, *, return_weights=True,
        wrap_rule=None, observe_round=None):
    """Run the time-aware schedule; omit final diagnostic weights with return_weights=False.

    mu_factor_min allows the schedule to slow down when rounds are cheap.
    wrap_rule(rule, mu, initial_mu) can modify continuation weights above mu=1.
    observe_round(x, mu, initial_mu, sub, final=...) receives the completed local output.
    """
    x = project(x, model.param)
    if budget.expired() and not return_weights:
        return x, None
    r = model.residuals(x)
    if budget.expired():
        return x, w_geman_mcclure(1.0, c)(r) if return_weights else None
    mu = float(np.clip(2.0 * np.max(r * r) / (c * c), 1.0, mu_max))
    initial_mu = mu
    sub = budget.share(time_share)                   # GNC, final stage included, ends by sub.deadline
    t_end = sub.deadline - 0.15 * sub.remaining()    # leave ~15% of the share for the final stage
    factor, rounds, t_start = mu_factor, 0, perf_counter()
    while not sub.expired():
        rule = w_geman_mcclure(mu, c)
        if wrap_rule is not None and mu > 1.0:
            rule = wrap_rule(rule, mu, initial_mu)
            if sub.expired():
                break
        x = local(model, x, rule, sub, max_iters=inner_iters, tag=f"{tag} mu={mu:.3g}")
        if observe_round is not None:
            observe_round(x, mu, initial_mu, sub, final=False)
        rounds += 1
        if mu <= 1.0:
            break
        per_round = (perf_counter() - t_start) / rounds
        rounds_left = int((t_end - perf_counter()) / max(per_round, 1e-9))
        if rounds_left <= 1:
            factor = mu                              # out of GNC time: jump to mu = 1
        else:
            factor = max(mu_factor if mu_factor_min is None else mu_factor_min, mu ** (1.0 / rounds_left))
        mu = max(1.0, mu / factor)
    if not sub.expired():
        x = local(model, x, w_geman_mcclure(1.0, c), sub, max_iters=final_iters, tag=f"{tag} mu=1")
        if observe_round is not None:
            observe_round(x, 1.0, initial_mu, sub, final=True)
    final_weights = w_geman_mcclure(1.0, c)(model.residuals(x)) if return_weights else None
    return x, final_weights


def run_gnc(param, max_time, *, x0=None, record=None, linear="cg"):
    """The team's optimizer convention: GNC from x0 (default param.x0) with cutoff C_MULT * delta (or
    C_MULT * median distance for squared-loss instances). Returns the best projected point offered."""
    model = Model(param)
    budget = Budget(model, max_time, record=record)
    x = project(param.x0 if x0 is None else x0, param)
    budget.offer(x, "start")
    scale = param.delta if param.loss == "huber" else float(np.median(param.dist))
    gnc(model, x, budget, C_MULT * scale, time_share=1.0, local=partial(weighted_lm, linear=linear),
        return_weights=False)
    result = x if budget.best_x is None else budget.best_x
    budget.record_final(result)
    return result
