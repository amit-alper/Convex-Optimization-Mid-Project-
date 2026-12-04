"""The localization objective with a fixed weight per edge, for solves guided by edge trust.

    f_w(x) = (1/|E|) sum_k w_k rho(r_k),   w_k in (0, 1]

With all weights 1 this is the official objective. Weights come from the outlier ensemble
(solvers/outliers/): suspect edges get small weights, so they pull less on the positions. The
grader always scores the unweighted objective, so a weighted solve is a means to reach a better
basin, and must be followed by a solve of the official objective.
"""

import numpy as np

from core.derivatives import Model


class WeightedModel(Model):
    """Model whose objective, gradient, and least-squares weights include a weight per edge."""

    def __init__(self, param, edge_weights=None):
        super().__init__(param)
        if edge_weights is None:
            edge_weights = np.ones(self.n_edges)
        self.edge_weights = np.asarray(edge_weights, dtype=float)
        if self.edge_weights.shape != (self.n_edges,) or np.any(self.edge_weights < 0):
            raise ValueError("edge_weights must be one non-negative value per edge")

    def losses(self, r):
        """rho(r) for each edge (unweighted)."""
        if self.huber:
            a = np.abs(r)
            return np.where(a <= self.delta, 0.5 * r * r, self.delta * a - 0.5 * self.delta ** 2)
        return 0.5 * r * r

    def objective(self, x):
        return float(np.mean(self.edge_weights * self.losses(self.residuals(x))))

    def gradient(self, x):
        r, u = self.edge_terms(x)
        contribution = u * (self.edge_weights * self.loss_slope(r) / self.n_edges)[:, None]
        result = self.incidence.T @ contribution
        result[self.anchor] = 0
        return result

    def least_squares_weights(self, r):
        """W in the Gauss-Newton system J^T W J: edge weight times the Huber IRLS weight."""
        return self.edge_weights * self.huber_weights(r)
