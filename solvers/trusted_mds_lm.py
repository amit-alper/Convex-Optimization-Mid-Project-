"""Ablation for trust_recycle.py: the trusted MDS start, then LM on the official objective.

trust_recycle.py with no weighted cycles. Comparing it with mds_lm.py isolates the trusted start;
comparing it with trust_recycle.py isolates the weighted recycling.
"""

import trust_recycle


def solve(param, max_time, *, record=None):
    return trust_recycle.solve(param, max_time, record=record, cycles=0)


def solver(param, max_time):
    return solve(param, max_time)
