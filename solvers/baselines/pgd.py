"""Projected gradient descent from the course start x0 (algorithm in optimizers/pgd.py)."""

import sys
from pathlib import Path

if str(Path(__file__).resolve().parents[1]) not in sys.path:  # solvers/, so the course runner can run this file
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from optimizers.pgd import run_pgd


def solver(param, max_time):
    return run_pgd(param, max_time)


# The shared trace command calls solve with an optional recording callback.
solve = run_pgd
