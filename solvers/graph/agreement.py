"""Truth-free checks on solutions: where two solutions disagree, and which edges a solution rejects.

There is no ground truth, so a solution can only be judged by the official objective and by
consistency: with the triangle flags, and with other solutions. Anchors fix the frame, so
positions from different solvers are compared directly, without alignment.
"""

import numpy as np


def node_displacement(x, y):
    """Distance between each node's position in two solutions (n,)."""
    return np.linalg.norm(np.asarray(x) - np.asarray(y), axis=1)


def residual_threshold(param, residuals):
    """|r| above which a solution treats an edge as an outlier.

    Huber: delta, where the loss turns linear. Squared loss has no delta, so use three robust
    standard deviations of the residuals (1.4826 * median |r|).
    """
    if param.loss == "huber":
        return float(param.delta)
    return 3.0 * 1.4826 * float(np.median(np.abs(residuals)))


def residual_outliers(param, x):
    """Boolean mask of edges whose residual at x exceeds residual_threshold."""
    residuals = param.residuals(np.asarray(x, dtype=float))
    return np.abs(residuals) > residual_threshold(param, residuals)


def edge_losses(param, x):
    """Official loss rho(r) of each edge at x (the objective is their mean)."""
    r = param.residuals(np.asarray(x, dtype=float))
    if param.loss == "huber":
        a = np.abs(r)
        return np.where(a <= param.delta, 0.5 * r * r, param.delta * a - 0.5 * param.delta ** 2)
    return 0.5 * r * r


def node_strain(param, x, trusted):
    """Where a solution is folded or crumpled: (unfit, strain).

    unfit:  (m,) bool, trusted edges with |r| > threshold (Huber delta) at x.
    strain: (n,) share of each node's trusted edges that are unfit (0 for a node with none).
    With 3% noise almost every correct edge fits within delta, so high strain marks a region in
    the wrong shape (experiment 03, fold strain). `trusted` is a boolean mask over the edges.
    """
    trusted = np.asarray(trusted, dtype=bool)
    residuals = param.residuals(np.asarray(x, dtype=float))
    unfit = trusted & (np.abs(residuals) > residual_threshold(param, residuals))
    incident = np.bincount(param.edges[trusted].ravel(), minlength=param.n)
    bad = np.bincount(param.edges[unfit].ravel(), minlength=param.n)
    return unfit, bad / np.maximum(incident, 1)
