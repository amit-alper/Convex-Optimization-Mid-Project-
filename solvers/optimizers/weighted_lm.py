"""Levenberg-Marquardt on the edge-weighted objective (core.weighted.WeightedModel).

The same damped Gauss-Newton step as the baseline (optimizers/levenberg_marquardt.py), with W the
edge weight times the Huber IRLS weight:

    (J^T W J + lambda diag(J^T W J)) step = -J^T W r

A projected trial is accepted only if the weighted objective decreases. With edge_weights=None it
minimizes the official objective. The baseline file stays unchanged; this one is meant to be
called several times in a row (recycling), so it uses the whole max_time it is given (the caller
keeps the safety margin) and can carry its timing estimate and damping across calls in `state`.
"""

from math import ceil
from time import perf_counter

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from problem import project
from core.weighted import WeightedModel


MIN_TRIAL_TIME = 0.025       # first reserve before any trial has been timed
TRIAL_TIME_FACTOR = 2.0      # reserve at least twice the slowest completed trial
LAMBDA_START = 1e-3
LAMBDA_DOWN = 0.3
LAMBDA_UP = 10.0
LAMBDA_MAX = 1e12


def new_state():
    """Timing and damping carried between calls (one dict per solver run)."""
    return {"trial_time": MIN_TRIAL_TIME, "damping": LAMBDA_START, "iterations": 0}


def run_weighted_lm(param, max_time, *, x0=None, edge_weights=None, state=None, record=None,
                    iteration_offset=0, time_offset=0.0):
    """Run weighted LM for up to max_time seconds and return the last accepted point.

    state:  dict from new_state(), updated in place (trial time, damping, iteration count).
    record: record(x, iteration=, elapsed_s=) on a geometric schedule; iteration_offset and
            time_offset shift the recorded numbers so several calls form one trace.
    """
    started = perf_counter()
    deadline = started + max_time
    state = new_state() if state is None else state
    x = project(param.x0 if x0 is None else x0, param)
    if deadline - perf_counter() < state["trial_time"]:
        return x

    model = WeightedModel(param, edge_weights)
    value = model.objective(x)
    damping = max(state["damping"], LAMBDA_START * 1e-3)
    iteration = last_recorded = 0
    next_snapshot = 1
    while deadline - perf_counter() >= state["trial_time"] and damping < LAMBDA_MAX:
        r = model.residuals(x)
        jac = model.jacobian(x)
        weights = model.least_squares_weights(r)
        normal = (jac.T @ sp.diags(weights) @ jac).tocsc()
        rhs = -(jac.T @ (weights * r))
        diagonal = normal.diagonal()
        scaling = np.maximum(diagonal, 1e-12 * max(diagonal.max(), 1e-300))
        vector = model.to_vector(x)

        accepted = False
        while damping < LAMBDA_MAX:
            trial_started = perf_counter()
            if deadline - trial_started < state["trial_time"]:
                break
            step = spsolve(normal + sp.diags(damping * scaling, format="csc"), rhs)
            candidate = project(model.to_positions(vector + step, x), param)
            candidate_value = model.objective(candidate)
            trial_finished = perf_counter()
            if trial_finished >= deadline:
                break
            state["trial_time"] = max(state["trial_time"], TRIAL_TIME_FACTOR * (trial_finished - trial_started))
            if candidate_value < value:
                x, value = candidate, candidate_value
                damping *= LAMBDA_DOWN
                accepted = True
                break
            damping *= LAMBDA_UP
        if not accepted:
            break

        iteration += 1
        if record is not None and iteration == next_snapshot:
            record(x, iteration=iteration_offset + iteration,
                   elapsed_s=time_offset + perf_counter() - started)
            last_recorded, next_snapshot = iteration, ceil(1.25 * iteration)

    if record is not None and iteration > last_recorded:
        record(x, iteration=iteration_offset + iteration, elapsed_s=time_offset + perf_counter() - started)
    state["damping"] = damping
    state["iterations"] += iteration
    return x
