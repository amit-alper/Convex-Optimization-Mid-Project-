"""Rubber-band starts with random spring weights, for testing an ensemble of starts.

The reviewed start (initialization/rubber_band.spread_rubber_band_start) gives every measured edge a
spring of strength 1. Here each strength is drawn from a log-normal distribution with mean 1:

    w = exp(sigma * Z - sigma^2 / 2),   Z ~ N(0, 1)

so the weights stay positive (the grounded Laplacian stays positive definite) and sigma = 0 gives
exactly the reviewed start. To first order a weight change moves the free sensors by
-L_ff^{-1} dL x, so the noise mostly moves the soft, large-scale modes of the layout.

jittered_harmonic_start is the control: the same rubber band and spread, but white noise is added to
the rubber-band positions instead. It separates "random weights" from "any random perturbation".

Experiment: experiments/starts/11-harmonic-weight-ensemble.
"""

import numpy as np

from problem import project
from core.features import anchor_spread
from initialization.rubber_band import harmonic_start, spread


def lognormal_weights(n_edges, sigma, seed):
    """Positive spring weights with mean 1; all ones when sigma is 0."""
    if sigma == 0:
        return np.ones(n_edges)
    z = np.random.default_rng(seed).standard_normal(n_edges)
    return np.exp(sigma * z - 0.5 * sigma * sigma)


def noisy_harmonic(param, sigma, seed, budget=None):
    """The rubber band with log-normal spring weights, before spread."""
    return harmonic_start(param, weights=lognormal_weights(len(param.dist), sigma, seed), budget=budget)


def jittered_harmonic(param, scale, seed, budget=None):
    """The unit-weight rubber band plus Gaussian noise on the free sensors, RMS displacement `scale`."""
    x = harmonic_start(param, budget=budget)
    noise = np.random.default_rng(seed).standard_normal((len(param.free), param.q))
    rms = np.sqrt(np.mean(np.sum(noise * noise, axis=1)))
    x[param.free] += scale * noise / max(rms, 1e-300)
    return project(x, param)


def noisy_harmonic_start(model, budget, *, sigma, seed):
    """Pipeline start (model, budget) -> x: log-normal-weight rubber band, then spread."""
    param = model.param
    return spread(param, noisy_harmonic(param, sigma, seed, budget), budget)


def jittered_harmonic_start(model, budget, *, scale, seed):
    """Pipeline start (model, budget) -> x: jittered rubber band, then spread."""
    param = model.param
    return spread(param, jittered_harmonic(param, scale, seed, budget), budget)


def uses_rubber_band(param, spread_min):
    """True where gnc_v5 would choose the rubber band: Huber loss, anchors not collinear."""
    return param.loss == "huber" and anchor_spread(param) > spread_min


def with_start(start, spread_min):
    """wrap_recipe for gnc_v5_lbfgsb.run: replace only the rubber-band start, keep every step."""
    def wrap(build):
        def recipe(model, max_time):
            initialize, steps = build(model, max_time)
            if uses_rubber_band(model.param, spread_min):
                initialize = start
            return initialize, steps

        return recipe

    return wrap
