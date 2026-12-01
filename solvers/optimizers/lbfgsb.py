"""Experimental bounded L-BFGS over the free sensor coordinates."""

from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, minimize

from problem import project


class _DeadlineReached(Exception):
    """Unwind SciPy even if it is still evaluating a line search."""


def lbfgsb(model, x, budget, *, tag="polish lbfgsb", fused=False, minimizer=None):
    """Return the best feasible graded point evaluated before the deadline."""
    start = project(x, model.param)
    # Finalization publishes the cached score. Allow extra time for diagnostic recorders.
    finalize_reserve = 0.005
    if model.n_vars == 0 or budget.expired(margin=finalize_reserve):
        return start
    fused = fused and model.q == 2

    best_x, best_f = start, np.inf
    best_at = published = None
    longest_evaluation = longest_gradient = 0.0
    iteration = 0

    def publish_best():
        nonlocal published, finalize_reserve
        if best_at is not None and best_x is not published:
            started = perf_counter()
            budget.offer_scored(best_x, best_f, tag, evaluated_at=best_at)
            published = best_x
            finalize_reserve = max(finalize_reserve, 2 * (perf_counter() - started))

    def evaluate(vector):
        nonlocal best_x, best_f, best_at, longest_evaluation, longest_gradient
        if budget.expired(margin=finalize_reserve + longest_evaluation):
            raise _DeadlineReached
        started = perf_counter()
        trial = model.to_positions(vector, start)
        if fused:
            residuals, difference, length = model.edge_geometry(trial)
            value = model.loss_from_residuals(residuals)
        else:
            value = model.objective(trial)
        scored_at = perf_counter()
        if scored_at >= budget.deadline:
            raise _DeadlineReached
        if value < best_f and np.isfinite(value) and np.all((vector >= 0) & (vector <= 1)):
            best_x, best_f, best_at = trial, value, scored_at

        # The graded score is already available even if the gradient no longer fits.
        if budget.expired(margin=finalize_reserve + longest_gradient):
            raise _DeadlineReached
        gradient_started = perf_counter()
        if fused:
            direction = model.unit_directions(difference, length)
            gradient = model.to_vector(model.gradient_from_edge_terms(residuals, direction))
        else:
            gradient = model.to_vector(model.gradient(trial))
        finished = perf_counter()
        longest_gradient = max(longest_gradient, finished - gradient_started)
        longest_evaluation = max(longest_evaluation, finished - started)
        if budget.expired(margin=finalize_reserve):
            raise _DeadlineReached
        return value, gradient

    def record_progress(_vector):
        nonlocal iteration
        if budget.expired(margin=finalize_reserve):
            raise _DeadlineReached
        iteration += 1
        if iteration == 1 or iteration % 20 == 0:
            publish_best()

    minimize_run = minimize if minimizer is None else minimizer
    try:
        minimize_run(
            evaluate, model.to_vector(start), method="L-BFGS-B", jac=True,
            bounds=Bounds(0.0, 1.0), callback=record_progress,
            # Objectives and gradients use the scale of the mean course loss.
            options={"ftol": np.finfo(float).eps, "gtol": 1e-10, "maxiter": 10**9, "maxfun": 10**9},
        )
    except _DeadlineReached:
        pass
    publish_best()
    return best_x
