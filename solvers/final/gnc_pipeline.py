"""gnc_v5: robust start -> squared-loss LM warm-up -> GNC (discount wrong distances) -> polish.

Start (choose_start):
  squared loss (no wrong distances, A):  MDS-MAP (initialization/baseline_initialization.mds_start)
  Huber, anchors not collinear (C, D):   rubber band + spread (initialization/rubber_band.py)
  Huber, collinear anchors (B):          hop-count MDS (initialization/hop_mds.py); a layout and its mirror
                                         fit collinear anchors equally well, and the rubber band picks badly
Steps (Huber only for the first two):
  warmup      a few LM iterations on the squared loss       optimizers/weighted_lm.py
  gnc         Geman-McClure GNC, cutoff c = 2 delta          optimizers/gnc.py
  polish lm   LM on the graded loss until it stalls          optimizers/weighted_lm.py
  polish pgd  projected gradient (BB steps) to the deadline  optimizers/bb_pgd.py
All LM linear solves use preconditioned CG. Every step offers its points to one Budget (core/budget.py,
internal deadline 0.85 max_time), and the solver returns the best projected point any step offered.
Tunable values are in CONFIG.
"""

import sys
from pathlib import Path

if str(Path(__file__).resolve().parents[1]) not in sys.path:  # solvers/, so the course runner can run this file
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from functools import partial

from core.budget import Budget
from core.derivatives import Model
from core.features import anchor_spread
from core.pipeline import solve as run_recipe
from core.weights import w_for_loss, w_squared
from initialization.baseline_initialization import mds_start
from initialization.hop_mds import hop_mds_start
from initialization.rubber_band import spread_rubber_band_start
from optimizers.bb_pgd import bb_pgd
from optimizers.gnc import gnc
from optimizers.weighted_lm import weighted_lm


BB_PGD_TAG = "polish pgd"


CONFIG = {
    "spread_min": 0.1,          # anchor_spread below this: collinear anchors, use hop-count MDS
    "linear": "cg",             # LM linear solves: "cg" (inexact, fast) or "direct" (sparse LU)
    "warmup_iters": 5,          # LM iterations on the squared loss before GNC
    "c_mult": 2.0,              # GNC cutoff c = c_mult * delta
    "mu_factor": 1.4,           # slowest GNC schedule: mu is divided by at least this per round
    "mu_factor_min": None,      # if set, GNC may slow down to this factor to use its whole time share
    "inner_iters": 3,           # LM iterations per GNC round
    "final_iters": 10,          # LM iterations at mu = 1
    "gnc_time_share": 0.6,      # share of the remaining time GNC may use (the rest: polish)
    "polish_lm_share": 0.5,     # polish: LM on the graded loss until it stalls (at most this share
    "polish_lm_rtol": 1e-6,     #   of the time left), then projected gradient until the deadline
}


def choose_start(model, budget, cfg=CONFIG):
    param = model.param
    if param.loss != "huber":
        return mds_start(param, deadline=budget.deadline)
    if anchor_spread(param) > cfg["spread_min"]:
        return spread_rubber_band_start(param, budget)
    return hop_mds_start(param, deadline=budget.deadline)


def recipe(model, max_time, cfg=CONFIG, *, final_polish=None):
    """Build the recipe, optionally using a (name, step) pair for its final polish."""
    local = partial(weighted_lm, linear=cfg["linear"])
    graded = w_for_loss(model.param.loss, model.param.delta)
    steps = []
    if model.param.loss == "huber":
        c = cfg["c_mult"] * model.param.delta
        steps.append(("warmup (squared)", lambda m, x, b: local(m, x, w_squared(), b,
                                                                max_iters=cfg["warmup_iters"], tag="warmup")))
        steps.append(("gnc", lambda m, x, b: gnc(m, x, b, c, mu_factor=cfg["mu_factor"],
                                                 mu_factor_min=cfg["mu_factor_min"],
                                                 inner_iters=cfg["inner_iters"],
                                                 final_iters=cfg["final_iters"],
                                                 time_share=cfg["gnc_time_share"], local=local,
                                                 return_weights=False)[0]))
    steps.append(("polish lm", lambda m, x, b: local(m, x, graded, b.share(cfg["polish_lm_share"]),
                                                    max_iters=10**9, rtol=cfg["polish_lm_rtol"],
                                                    tag="polish lm")))
    if final_polish is None:
        final_polish = (BB_PGD_TAG, partial(bb_pgd, tag=BB_PGD_TAG))
    steps.append(final_polish)
    return (lambda m, b: choose_start(m, b, cfg)), steps


def initialize(param, max_time):
    """The start alone, for benchmarking it as a standalone initializer (README)."""
    model = Model(param)
    return choose_start(model, Budget(model, max_time))


def run(param, max_time, *, record=None, verbose=False):
    """Returns (x, budget); budget.log lists every offered point (experiments/pipelines/inspect_run.py)."""
    return run_recipe(param, max_time, recipe, verbose=verbose, record=record)


def solve(param, max_time, *, record=None):
    return run(param, max_time, record=record)[0]


def solver(param, max_time):
    return solve(param, max_time)
