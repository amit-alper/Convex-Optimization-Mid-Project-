"""Experimental gnc_v5 with L-BFGS-B as its final polishing stage."""

from core.pipeline import solve as run_recipe
from gnc_v5 import recipe as original_recipe
from optimizers.lbfgsb import lbfgsb


def recipe(model, max_time):
    initialize, steps = original_recipe(model, max_time)
    if steps[-1][0] != "polish pgd":
        raise ValueError("Expected gnc_v5 to end with BB-PGD")
    return initialize, [*steps[:-1], ("polish lbfgsb", lbfgsb)]


def run(param, max_time, *, record=None, verbose=False, finish=None):
    return run_recipe(param, max_time, recipe, record=record, verbose=verbose, score_final_step=False, finish=finish)


def solve(param, max_time, *, record=None):
    return run(param, max_time, record=record)[0]


def solver(param, max_time):
    return solve(param, max_time)
