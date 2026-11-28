"""Detectors based on the triangle inequality of the measured distances (no positions needed)."""

import numpy as np


def triangle_violation(ctx):
    """Fraction of the edge's triangles that violate the triangle inequality (nan in no triangle)."""
    return ctx.triangles.fraction.copy()


BLAME_ROUNDS = 10
BLAME_FLOOR = 1e-3


def triangle_blame(ctx, rounds=BLAME_ROUNDS):
    """Violated-triangle score that discounts blame already explained by another suspect edge.

    A violated triangle usually holds one wrong edge, but triangle_violation charges all three.
    Here each violated triangle splits one unit of blame among its edges in proportion to their
    current suspicion, and an edge's new suspicion is its total blame divided by its triangle
    count. Starting from triangle_violation, an innocent edge that keeps meeting the same wrong
    neighbor loses suspicion round by round. This is the AlphaFold triangle-update idea: an
    edge's state is refined from the states of the edges it closes triangles with.

    The returned score is sqrt(violated fraction * mean blame share in violated triangles): high
    only for an edge that is often in violated triangles AND takes most of the blame there. The
    square root keeps it on roughly the same scale as triangle_violation.
    """
    scores = ctx.triangles
    suspicion = np.nan_to_num(scores.fraction, nan=0.0)
    bad = scores.triangles[scores.violated]
    blame = np.zeros(ctx.m)
    for _ in range(rounds):
        share = np.maximum(suspicion[bad], BLAME_FLOOR)
        share /= share.sum(axis=1, keepdims=True)
        blame = np.bincount(bad.ravel(), weights=share.ravel(), minlength=ctx.m)
        suspicion = np.divide(blame, scores.count, out=np.zeros(ctx.m), where=scores.count > 0)
    mean_share = np.divide(blame, scores.violated_count, out=np.zeros(ctx.m),
                           where=scores.violated_count > 0)
    fraction = np.nan_to_num(scores.fraction, nan=0.0)
    return np.where(scores.count > 0, np.sqrt(fraction * mean_share), np.nan)
