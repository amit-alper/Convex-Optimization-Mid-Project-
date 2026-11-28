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
