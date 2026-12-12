"""Experimental entry point for comparing initializers in the reviewed combined solver."""

import sys
from pathlib import Path

if str(Path(__file__).resolve().parents[1]) not in sys.path:  # solvers/, so the course runner can run this file
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from functools import partial

import final.combined_solver as combined
from final.gnc_pipeline import CONFIG
from initialization.trust_aware import trust_aware_start


def pass_through(recipe):
    return recipe


def with_trust_initializer(build):
    def recipe(model, max_time):
        initialize, steps = build(model, max_time)
        return partial(trust_aware_start, fallback=initialize, spread_min=CONFIG["spread_min"]), steps

    return recipe


def run(param, max_time, *, record=None, verbose=False, repeat_lift=True, trust_initializer=False):
    """Use the reviewed start by default. Enable trust explicitly for planar Huber trials."""
    use_trust = trust_initializer and param.loss == "huber" and param.q == 2
    return combined.run(param, max_time, record=record, verbose=verbose, repeat_lift=repeat_lift,
                        wrap_recipe=with_trust_initializer if use_trust else pass_through)


def solve(param, max_time, *, record=None, trust_initializer=False):
    return run(param, max_time, record=record, trust_initializer=trust_initializer)[0]


def solver(param, max_time):
    return solve(param, max_time)
