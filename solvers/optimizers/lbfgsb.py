"""Experimental bounded L-BFGS over the free sensor coordinates."""

from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, minimize

from problem import project


class _DeadlineReached(Exception):
    """Unwind SciPy even if it is still evaluating a line search."""


def lbfgsb(model, x, budget, *, tag="polish lbfgsb"):
    """Return the best feasible graded point evaluated before the deadline."""
    start = project(x, model.param)
    return_reserve = 0.005
    if model.n_vars == 0 or budget.expired(margin=return_reserve):
        return start

    best_x, best_f = start, np.inf
    longest_evaluation = 0.0
    iteration = 0

    def evaluate(vector):
        nonlocal best_x, best_f, longest_evaluation
        if budget.expired(margin=return_reserve + longest_evaluation):
            raise _DeadlineReached
        started = perf_counter()
        trial = model.to_positions(vector, start)
        value = model.objective(trial)
        gradient = model.to_vector(model.gradient(trial))
        longest_evaluation = max(longest_evaluation, perf_counter() - started)
        if budget.expired():
            raise _DeadlineReached
        if np.isfinite(value) and value < best_f:
            # SciPy bounds the vector, and the reconstructed point keeps the projected anchors.
            best_x, best_f = trial, value
        return value, gradient

    def record_progress(_vector):
        nonlocal iteration
        iteration += 1
        if (iteration == 1 or iteration % 20 == 0) and not budget.expired(margin=return_reserve):
            budget.offer(best_x, tag)

    try:
        minimize(
            evaluate, model.to_vector(start), method="L-BFGS-B", jac=True,
            bounds=Bounds(0.0, 1.0), callback=record_progress,
            # Objectives and gradients use the scale of the mean course loss.
            options={"ftol": np.finfo(float).eps, "gtol": 1e-10, "maxiter": 10**9, "maxfun": 10**9},
        )
    except _DeadlineReached:
        pass
    if not budget.expired():
        budget.offer(best_x, tag)
    return best_x
