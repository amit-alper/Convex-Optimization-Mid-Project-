"""Explicit course arm for the archived trust-aware initialization experiment."""

from functools import partial

from gnc_v5_lbfgsb_trust_initializer import run as run_initializer, solve as solve_initializer


run = partial(run_initializer, trust_initializer=True)
solve = partial(solve_initializer, trust_initializer=True)


def solver(param, max_time):
    return solve(param, max_time)
