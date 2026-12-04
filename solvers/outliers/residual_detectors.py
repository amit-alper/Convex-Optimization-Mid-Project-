"""Detectors that need positions from a solver (they abstain with nan when ctx.x is None)."""

import numpy as np

from graph.agreement import residual_threshold


def large_residual(ctx):
    """|r| relative to the outlier threshold (Huber delta): 0 at r = 0, 1 at twice the threshold.

    Only as good as the positions: in a wrong basin, correct edges also get large residuals.
    """
    if ctx.residuals is None:
        return np.full(ctx.m, np.nan)
    threshold = residual_threshold(ctx.param, ctx.residuals)
    if threshold <= 0:
        return np.zeros(ctx.m)
    return np.clip(np.abs(ctx.residuals) / (2.0 * threshold), 0.0, 1.0)


GM_CUTOFF = 2.0          # c = GM_CUTOFF * delta, the GNC pipeline's cutoff (gnc_v5 CONFIG c_mult)


def geman_mcclure_residual(ctx, c_mult=GM_CUTOFF):
    """1 - w, with w = (c^2 / (c^2 + r^2))^2 the Geman-McClure IRLS weight at mu = 1.

    The same formula as w_geman_mcclure(1, c) in the GNC pipeline (core/weights.py there), so this
    scores an edge as an outlier exactly when GNC's final weights discount it. Squared-loss
    instances have no delta, so the cutoff is c_mult times the residual_threshold scale. Abstains
    (nan) without positions; like large_residual, it is only as good as the positions.
    """
    if ctx.residuals is None:
        return np.full(ctx.m, np.nan)
    scale = ctx.param.delta if ctx.param.loss == "huber" else residual_threshold(ctx.param, ctx.residuals)
    c2 = (c_mult * scale) ** 2
    if c2 <= 0:
        return np.zeros(ctx.m)
    r2 = ctx.residuals ** 2
    return 1.0 - (c2 / (c2 + r2)) ** 2
