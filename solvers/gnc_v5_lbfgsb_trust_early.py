"""Reviewed initialization, trusted warm-up and fading-trust GNC."""

from functools import partial

import gnc_v5_lbfgsb_combined_lifting as combined
from refinement.trust_early import with_early_trust


def run(param, max_time, *, record=None, verbose=False, repeat_lift=True, trust_initializer=False):
    wrap_recipe = partial(with_early_trust, trust_initializer=trust_initializer)
    return combined.run(param, max_time, record=record, verbose=verbose, repeat_lift=repeat_lift,
                        wrap_recipe=wrap_recipe)


def solve(param, max_time, *, record=None, trust_initializer=False):
    return run(param, max_time, record=record, trust_initializer=trust_initializer)[0]


def solver(param, max_time):
    return solve(param, max_time)
