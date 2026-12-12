"""Trusted MDS start, trust-weighted recycled LM, official LM polish; return the best stage.

1. Score every edge with the graph detectors (solvers/outliers/) and turn the scores into weights.
2. Start from MDS whose shortest paths route around suspect edges (initialization/trusted_mds.py).
3. Recycle: weighted LM, re-score with the residuals, repeat; then LM on the official objective
   (refinement/recycle.py).
4. Return the stage output with the lowest official objective.
"""

import sys
from pathlib import Path

if str(Path(__file__).resolve().parents[1]) not in sys.path:  # solvers/, so the course runner can run this file
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from time import perf_counter

from problem import objective
from initialization.baseline_initialization import from_x0
from initialization.trusted_mds import trusted_mds_start
from refinement.recycle import CYCLES, edge_weights, recycle


TIME_FRACTION = 0.9      # return by 0.9 max_time, like the baselines
MDS_SHARE = 0.8          # MDS must finish within this share of the budget, or x0 is used (its
                         # time estimate is conservative: about 3.5 s for C, which runs in about 1.2 s)


def solve(param, max_time, *, record=None, cycles=CYCLES):
    started = perf_counter()
    deadline = started + TIME_FRACTION * max_time
    weights = edge_weights(param)
    x = trusted_mds_start(param, weights, deadline=started + MDS_SHARE * max_time)
    if x is None:
        x = from_x0(param)
    if record is not None:
        record(x, iteration=0, elapsed_s=perf_counter() - started)

    stages = [("start", x)] + recycle(param, x, deadline, weights, cycles=cycles, record=record,
                                      time_offset=perf_counter() - started)
    return min((positions for _, positions in stages), key=lambda positions: objective(positions, param))


def solver(param, max_time):
    return solve(param, max_time)
