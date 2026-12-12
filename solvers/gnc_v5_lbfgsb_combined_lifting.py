"""Use the reviewed lifting policy for each supported budget."""

import gnc_v5_lbfgsb_lifting as integrated
import gnc_v5_lbfgsb_repeated_lifting as repeated
import gnc_v5_lbfgsb_short_lifting as short


def run(param, max_time, *, record=None, verbose=False, repeat_lift=True, wrap_recipe=None):
    if max_time == short.OFFICIAL_BUDGET_S:
        return short.run(param, max_time, record=record, verbose=verbose, wrap_recipe=wrap_recipe)

    run_long = repeated.run if repeat_lift else integrated.run
    return run_long(param, max_time, record=record, verbose=verbose, wrap_recipe=wrap_recipe)


def solve(param, max_time, *, record=None, repeat_lift=True):
    return run(param, max_time, record=record, repeat_lift=repeat_lift)[0]


def solver(param, max_time):
    return solve(param, max_time)
