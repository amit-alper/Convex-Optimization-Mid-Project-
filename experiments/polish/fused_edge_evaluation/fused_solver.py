"""Opt in to fused 2D evaluation for both integrated L-BFGS-B stages."""

from functools import partial

import final.lifting as integrated
from optimizers.lbfgsb import lbfgsb


def solver(param, max_time):
    return integrated.solve(param, max_time, polish=partial(lbfgsb, fused=True))
