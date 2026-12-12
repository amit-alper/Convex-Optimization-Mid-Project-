"""Ablation for trust_recycle.py: the baseline MDS start, then LM on the official objective.

Same optimizer, timing, and best-stage return as trust_recycle.py, but no edge weights anywhere.
Comparing the two isolates what the outlier weights add.
"""

import sys
from pathlib import Path

if str(Path(__file__).resolve().parents[1]) not in sys.path:  # solvers/, so the course runner can run this file
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from time import perf_counter

from problem import objective
from initialization.baseline_initialization import mds_start
from optimizers.edge_weighted_lm import run_weighted_lm


TIME_FRACTION = 0.9
MDS_SHARE = 0.8


def solve(param, max_time, *, record=None):
    started = perf_counter()
    deadline = started + TIME_FRACTION * max_time
    x = mds_start(param, deadline=started + MDS_SHARE * max_time)
    if record is not None:
        record(x, iteration=0, elapsed_s=perf_counter() - started)
    elapsed = perf_counter() - started
    polished = run_weighted_lm(param, deadline - perf_counter(), x0=x, record=record, time_offset=elapsed)
    return min((x, polished), key=lambda positions: objective(positions, param))


def solver(param, max_time):
    return solve(param, max_time)
