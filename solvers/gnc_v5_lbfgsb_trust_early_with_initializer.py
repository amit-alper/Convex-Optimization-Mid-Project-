"""Trust-aware initialization, trusted warm-up and fading-trust GNC."""

from functools import partial

from gnc_v5_lbfgsb_trust_early import run as run_early, solve as solve_early


run = partial(run_early, trust_initializer=True)
solve = partial(solve_early, trust_initializer=True)


def solver(param, max_time):
    return solve(param, max_time)
