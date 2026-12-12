"""Explicit course arm for the archived trust-aware initialization experiment."""

import sys
from pathlib import Path

if str(Path(__file__).resolve().parents[1]) not in sys.path:  # solvers/, so the course runner can run this file
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from functools import partial

from research.trust_initializer import run as run_initializer, solve as solve_initializer


run = partial(run_initializer, trust_initializer=True)
solve = partial(solve_initializer, trust_initializer=True)


def solver(param, max_time):
    return solve(param, max_time)
