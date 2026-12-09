"""Experiment 10 arm: the reviewed combined solver without its LM polish step.

Everything else is the reviewed solver (gnc_v5_lbfgsb_combined_lifting.py): the same start, warm-up,
GNC, L-BFGS-B polish, lifting policies and time reserves. L-BFGS-B starts from the GNC endpoint instead
of the LM endpoint. Where the time goes:
  20 s route: the upstream ends earlier, so lifting starts earlier and gets more of the 17 s.
  5 s route:  the upstream deadline is fixed (1.5 s is reserved for the lift), so L-BFGS-B gets the
              time LM used; the lift keeps its 1.5 s cap.
  squared-loss instances: L-BFGS-B alone after the MDS start.

Experiment: experiments/10-no-lm-polish.
"""

import gnc_v5_lbfgsb_combined_lifting as combined


DROPPED_STEP = "polish lm"


def drop_lm_polish(build):
    """wrap_recipe that removes only the LM polish step from the reviewed recipe."""
    def recipe(model, max_time):
        initialize, steps = build(model, max_time)
        return initialize, [(name, step) for name, step in steps if name != DROPPED_STEP]

    return recipe


def run(param, max_time, *, record=None, verbose=False, repeat_lift=True):
    return combined.run(param, max_time, record=record, verbose=verbose, repeat_lift=repeat_lift,
                        wrap_recipe=drop_lm_polish)


def solve(param, max_time, *, record=None):
    return run(param, max_time, record=record)[0]


def solver(param, max_time):
    return solve(param, max_time)
