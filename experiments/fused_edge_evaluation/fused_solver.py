"""Opt in to fused 2D evaluation for both integrated L-BFGS-B stages."""

from contextlib import contextmanager
from functools import partial

import gnc_v5_lbfgsb as upstream
import gnc_v5_lbfgsb_lifting as integrated
from optimizers import height_recovery
from optimizers.lbfgsb import lbfgsb


@contextmanager
def use_polisher(polish):
    initial, recovery = upstream.lbfgsb, height_recovery.lbfgsb
    upstream.lbfgsb = height_recovery.lbfgsb = polish
    try:
        yield
    finally:
        upstream.lbfgsb, height_recovery.lbfgsb = initial, recovery


def solver(param, max_time):
    with use_polisher(partial(lbfgsb, fused=True)):
        return integrated.solver(param, max_time)
