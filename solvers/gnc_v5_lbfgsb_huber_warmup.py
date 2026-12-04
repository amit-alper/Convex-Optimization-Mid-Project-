"""Reviewed solver with ordinary Huber weights in its warm-up."""

import gnc_v5
import gnc_v5_lbfgsb_combined_lifting as combined
from core.weights import w_huber


def with_huber_warmup(build):
    def recipe(model, max_time):
        initialize, steps = build(model, max_time)
        if model.param.loss != "huber":
            return initialize, steps

        rule = w_huber(model.param.delta)

        def warmup(m, x, budget):
            cfg = gnc_v5.CONFIG
            return gnc_v5.weighted_lm(m, x, rule, budget, max_iters=cfg["warmup_iters"],
                                      linear=cfg["linear"], tag="warmup")

        return initialize, [("warmup (huber)", warmup) if name == gnc_v5.WARMUP_STAGE else (name, step)
                            for name, step in steps]

    return recipe


def run(param, max_time, *, record=None, verbose=False, repeat_lift=True):
    return combined.run(param, max_time, record=record, verbose=verbose, repeat_lift=repeat_lift,
                        wrap_recipe=with_huber_warmup)


def solve(param, max_time, *, record=None):
    return run(param, max_time, record=record)[0]


def solver(param, max_time):
    return solve(param, max_time)
