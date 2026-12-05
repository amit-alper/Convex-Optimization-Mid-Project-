"""Run a solver recipe: a starting point, then a list of steps, under one Budget (core/budget.py).

A step is a function (model, x, budget) -> x. The result is the best projected point any step
offered. By default the pipeline also offers each step's output. A step that raises is skipped.
"""

import traceback
from time import perf_counter

import numpy as np

from problem import project
from core.budget import TIME_FRACTION, Budget
from core.derivatives import Model


def run_steps(model, initialize, steps, budget, *, score_final_step=True):
    """initialize: (model, budget) -> x.  steps: list of (name, step). Returns budget.best_x."""
    if budget.expired():
        return budget.best_x
    try:
        x = initialize(model, budget)
        budget.offer(x, "init")
    except Exception:
        if budget.verbose:
            traceback.print_exc()
        x = project(model.param.x0, model.param)
        budget.offer(x, "init (fallback x0)")
    for index, (name, step) in enumerate(steps):
        if budget.expired():
            break
        try:
            x = step(model, x, budget)
            if score_final_step or index < len(steps) - 1:
                budget.offer(x, name)
        except Exception:
            if budget.verbose:
                traceback.print_exc()
    return budget.best_x


def solve(param, max_time, recipe, *, frac=TIME_FRACTION, verbose=False, record=None,
          score_final_step=True, finish=None, reserve_s=0.0):
    """Build the model and budget, run recipe(model, max_time) -> (initialize, steps).

    Never raises; returns (x, budget) with x a finite n x q array (the projected x0 if all else fails).
    A final step that publishes its own scored result can set score_final_step=False.
    reserve_s withholds part of the internal budget from the recipe. finish(model, budget)
    gets the full deadline back and can offer more points before the final snapshot.
    """
    started = perf_counter()
    budget = x = None
    try:
        model = Model(param)
        budget = Budget(model, max_time, frac=frac, t0=started, verbose=verbose, record=record)
        deadline = budget.deadline
        budget.deadline = deadline - reserve_s
        try:
            try:
                initialize, steps = recipe(model, max_time)
            except Exception as error:
                budget.recipe_error = f"{type(error).__name__}: {error}"
                raise
            x = run_steps(model, initialize, steps, budget, score_final_step=score_final_step)
        finally:
            budget.deadline = deadline
        if finish is not None and reserve_s > 0 and x is None:
            # If no upstream score made its cutoff, prepare the feasible fallback
            # on the remaining clock. The expired upstream output is discarded.
            budget.offer(param.x0, "init (fallback x0)")
            x = budget.best_x
        if finish is not None and x is not None:
            try:
                finish(model, budget)
            finally:
                x = budget.best_x
    except Exception:
        if verbose:
            traceback.print_exc()
    if x is None or not np.all(np.isfinite(x)):
        x = np.clip(np.asarray(param.x0, dtype=float), 0.0, 1.0)
        x[param.anchor] = param.anchor_pos
    if budget is not None:
        budget.record_final(x)     # diagnostics only: a recorder error is not hidden
    return x, budget
