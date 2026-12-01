"""Projected gradient descent with Barzilai-Borwein steps, the last polish step of gnc_v5.

Barzilai-Borwein step sizes, with Armijo backtracking on the projected step. Points are offered to the
budget (core/budget.py) every `offer_every` iterations and at the end. The baseline optimizers/pgd.py
uses plain step doubling instead of BB steps.
"""

from time import perf_counter

import numpy as np

from problem import project
from core.budget import Budget
from core.derivatives import Model


def bb_pgd(model, x, budget, max_iters=10**9, tag="pgd", offer_every=20):
    param = model.param
    x = project(x, param)
    if budget.expired():
        return x
    f = model.objective(x)
    evaluated_at = perf_counter()
    if evaluated_at >= budget.deadline:
        return x
    G = model.gradient(x)
    step = 0.01 / max(np.max(np.abs(G)), 1e-300)        # first step moves the fastest node by 0.01
    for it in range(max_iters):
        if budget.expired():
            break
        accepted = False
        while not budget.expired():
            x_new = project(x - step * G, param)
            dx = x_new - x
            if budget.expired():
                break
            f_new = model.objective(x_new)
            scored_at = perf_counter()
            if scored_at >= budget.deadline:
                break
            G_new = model.gradient(x_new)
            if f_new <= f + 1e-4 * float(np.sum(G * dx)) or step < 1e-20:
                accepted = True
                break
            step *= 0.5
        if not accepted or not np.any(dx):
            break
        dg = G_new - G
        sy = float(np.sum(dx * dg))
        step = float(np.sum(dx * dx)) / sy if sy > 0 else step * 2.0
        x, f, G, evaluated_at = x_new, f_new, G_new, scored_at
        if offer_every and it % offer_every == 0:
            budget.offer_scored(x, f, tag, evaluated_at=evaluated_at)
    budget.offer_scored(x, f, tag, evaluated_at=evaluated_at)
    return x


def run_bb_pgd(param, max_time, *, x0=None, record=None):
    """The team's optimizer convention: BB-PGD from x0 (default param.x0), best point within 0.85 max_time."""
    model = Model(param)
    budget = Budget(model, max_time, record=record)
    start = bb_pgd(model, param.x0 if x0 is None else x0, budget)
    result = start if budget.best_x is None else budget.best_x
    budget.record_final(result)
    return result
