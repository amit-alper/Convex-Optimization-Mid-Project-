"""Perturb a converged planar layout, then polish it again: one extra optimization path.

A branch starts from the best planar point so far (the incumbent, e.g. after the L-BFGS-B polish),
moves it with one of three perturbations, and repolishes it on the official loss:

  weights  a few LM iterations on the official IRLS weights times random log-normal factors
           (mean 1). The loss changes, not the positions: the layout moves along its own soft,
           large-scale directions, as random spring weights did in experiment 05.
  modes    a random combination of the softest eigenvectors of the grounded, Huber-weighted graph
           Laplacian at the incumbent (soft_modes): a direct "move the big bends" step.
  jitter   independent Gaussian noise on every free sensor (control).

repolish = weighted LM on the official loss until it stalls, then L-BFGS-B, as at the end of gnc_v5.
The perturbation itself is never offered as a graded point; the repolish offers to the budget, which
keeps the best point, so a branch can never make the returned result worse.

Experiment: experiments/06-late-branch-perturbation.
"""

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

from problem import project
from core.budget import QuietBudget
from core.weights import w_for_loss
from optimizers.lbfgsb import lbfgsb
from optimizers.weighted_lm import weighted_lm


WEIGHT_ITERS = 10          # LM iterations on the perturbed weights
REPOLISH_RTOL = 1e-6       # same stall test as gnc_v5's LM polish


def lognormal(count, sigma, seed):
    """Positive factors with mean 1."""
    z = np.random.default_rng(seed).standard_normal(count)
    return np.exp(sigma * z - 0.5 * sigma * sigma)


def perturb_weights(model, x, budget, *, sigma, seed, iters=WEIGHT_ITERS):
    """Run LM on the official IRLS weights times fixed random factors; nothing is offered."""
    graded = w_for_loss(model.param.loss, model.param.delta)
    factors = lognormal(model.n_edges, sigma, seed)
    return weighted_lm(model, x, lambda r: graded(r) * factors, QuietBudget(budget), max_iters=iters,
                       offer=False, linear="cg", tag="perturb weights")


def soft_modes(model, x, count):
    """The `count` softest eigenvectors (columns) of the grounded Huber-weighted Laplacian at x."""
    param = model.param
    weights = model.huber_weights(model.residuals(x))
    grounded = model.incidence[:, param.free].tocsc()
    laplacian = grounded.T @ sp.diags(weights) @ grounded
    ridge = 1e-12 * max(laplacian.diagonal().max(), 1.0)       # a sensor with no path to an anchor
    laplacian = (laplacian + ridge * sp.identity(laplacian.shape[0])).tocsc()
    _, vectors = eigsh(laplacian, k=count, sigma=0, which="LM")
    return vectors


def displace(model, x, moves, amplitude):
    """Add moves (free sensors x q) scaled to RMS `amplitude` per free sensor, then project."""
    rms = np.sqrt(np.mean(np.sum(moves * moves, axis=1)))
    out = np.array(x, dtype=float)
    out[model.param.free] += amplitude * moves / max(rms, 1e-300)
    return project(out, model.param)


def perturb_modes(model, x, modes, *, amplitude, seed):
    """A random combination of the given soft modes, RMS displacement `amplitude`."""
    coefficients = np.random.default_rng(seed).standard_normal((modes.shape[1], model.q))
    return displace(model, x, modes @ coefficients, amplitude)


def perturb_jitter(model, x, *, amplitude, seed):
    """Independent Gaussian moves of every free sensor, RMS displacement `amplitude`."""
    moves = np.random.default_rng(seed).standard_normal((len(model.param.free), model.q))
    return displace(model, x, moves, amplitude)


def repolish(model, x, budget):
    """LM on the official loss until it stalls, then L-BFGS-B; returns L-BFGS-B's best point."""
    graded = w_for_loss(model.param.loss, model.param.delta)
    x = weighted_lm(model, x, graded, budget, max_iters=10**9, rtol=REPOLISH_RTOL, linear="cg",
                    tag="repolish lm")
    return lbfgsb(model, x, budget, tag="repolish lbfgsb")
