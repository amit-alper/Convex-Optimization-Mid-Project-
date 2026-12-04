"""Course-exact scoring for planar escape stages."""

import numpy as np

from core.derivatives import Model
from problem import huber, objective


FINAL_RESERVE_S = 0.015


class PlanarModel(Model):
    def objective(self, x):
        return objective(x, self.param)

    def loss_from_residuals(self, r):
        # Keep the course's arithmetic when the optimizer shares edge geometry.
        if self.huber:
            return float(np.mean(huber(r, self.delta)))
        return super().loss_from_residuals(r)
