"""Experimental gnc_v5 with L-BFGS-B as its final polishing stage."""

from functools import partial

from core.pipeline import solve as run_recipe
from gnc_v5 import recipe as original_recipe
from optimizers.lbfgsb import lbfgsb


def recipe(model, max_time, *, polish=None):
    final_polish = ("polish lbfgsb", lbfgsb if polish is None else polish)
    return original_recipe(model, max_time, final_polish=final_polish)


def run(param, max_time, *, record=None, verbose=False, finish=None, polish=None, wrap_recipe=None,
        reserve_s=0.0):
    def build(model, limit):
        selected = recipe if polish is None else partial(recipe, polish=polish)
        if wrap_recipe is not None:
            selected = wrap_recipe(selected)
        return selected(model, limit)

    return run_recipe(param, max_time, build, record=record, verbose=verbose, score_final_step=False,
                      finish=finish, reserve_s=reserve_s)


def solve(param, max_time, *, record=None):
    return run(param, max_time, record=record)[0]


def solver(param, max_time):
    return solve(param, max_time)
