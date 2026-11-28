"""IRLS weight rules for the weighted solvers (optimizers/weighted_lm.py, optimizers/gnc.py).

A robust loss rho(r) is minimized by iteratively reweighted least squares (IRLS): at the current
residuals r, set w = rho'(r) / r and minimize (1/2) sum w r^2 with w fixed. For the losses here the
weighted quadratic majorizes rho (they are concave in r^2), so a decrease of the weighted cost at fixed
weights also decreases the loss.

A weight rule is a function r -> w (array -> array of the same shape). The graded losses themselves
(rho and rho') are in core/derivatives.py.
"""

import numpy as np


TINY = 1e-300


def w_squared():
    """Squared loss: every edge has weight 1."""
    return lambda r: np.ones_like(r)


def w_huber(delta):
    """Huber loss: 1 inside delta, delta / |r| outside (same as Model.huber_weights)."""
    return lambda r: np.minimum(1.0, delta / np.maximum(np.abs(r), TINY))


def w_geman_mcclure(mu, c):
    """GNC surrogate of the truncated loss: rho_mu(r) = (mu c^2 r^2) / (2 (mu c^2 + r^2)).

    mu -> infinity gives the squared loss; mu = 1 is the Geman-McClure loss with scale c.
    """
    m = mu * c * c
    return lambda r: (m / (m + r * r)) ** 2


def w_for_loss(loss, delta):
    """The weight rule of the instance's graded loss ("squared" or "huber")."""
    return w_huber(delta) if loss == "huber" else w_squared()
