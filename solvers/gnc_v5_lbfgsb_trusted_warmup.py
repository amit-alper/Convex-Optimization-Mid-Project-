"""Reviewed solver with graph trust in its squared-loss warm-up."""

from functools import partial

import gnc_v5_lbfgsb_combined_lifting as combined
from refinement.trust_early import with_early_trust


def run(param, max_time, *, record=None, verbose=False, repeat_lift=True):
    wrap_recipe = partial(with_early_trust, fade_gnc=False)
    return combined.run(param, max_time, record=record, verbose=verbose, repeat_lift=repeat_lift,
                        wrap_recipe=wrap_recipe)


def solve(param, max_time, *, record=None):
    return run(param, max_time, record=record)[0]


def solver(param, max_time):
    return solve(param, max_time)
