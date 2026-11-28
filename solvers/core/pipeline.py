"""Run a solver recipe: a starting point, then a list of steps, under one Budget (core/budget.py).

A step is a function (model, x, budget) -> x. Every step's output is offered to the budget, and the
result is the best projected point any step offered (not necessarily the last one). A step that raises
is skipped, so a bug in an experimental step costs its time but never the whole run.
"""

import traceback
from time import perf_counter

import numpy as np

from problem import project
from core.budget import TIME_FRACTION, Budget
from core.derivatives import Model


def run_steps(model, initialize, steps, budget):
    """initialize: (model, budget) -> x.  steps: list of (name, step). Returns budget.best_x."""
    try:
        x = initialize(model, budget)
        budget.offer(x, "init")
    except Exception:
        if budget.verbose:
            traceback.print_exc()
        x = project(model.param.x0, model.param)
        budget.offer(x, "init (fallback x0)")
    for name, step in steps:
        if budget.expired():
            break
        try:
            x = step(model, x, budget)
            budget.offer(x, name)
        except Exception:
            if budget.verbose:
                traceback.print_exc()
    return budget.best_x


def solve(param, max_time, recipe, *, frac=TIME_FRACTION, verbose=False, record=None):
    """Build the model and budget, run recipe(model, max_time) -> (initialize, steps).

    Never raises; returns (x, budget) with x a finite n x q array (the projected x0 if all else fails).
    """
    started = perf_counter()
    budget = x = None
    try:
        model = Model(param)
        budget = Budget(model, max_time, frac=frac, t0=started, verbose=verbose, record=record)
        initialize, steps = recipe(model, max_time)
        x = run_steps(model, initialize, steps, budget)
    except Exception:
        if verbose:
            traceback.print_exc()
    if x is None or not np.all(np.isfinite(x)):
        x = np.clip(np.asarray(param.x0, dtype=float), 0.0, 1.0)
        x[param.anchor] = param.anchor_pos
    if budget is not None:
        budget.record_final(x)     # diagnostics only: a recorder error is not hidden
    return x, budget
