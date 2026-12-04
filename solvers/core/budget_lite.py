"""A minimal stand-in for core.budget.Budget of the GNC pipeline (branch feature/localization-solver).

Steps and starts written for that pipeline take a `budget` and use only these members:

    budget.deadline        perf_counter time by which the step must return
    budget.remaining()     seconds left
    budget.expired()       True once the deadline has passed
    budget.share(f)        a sub-budget ending after fraction f of the time left now
    budget.offer(x, tag)   project x, score it with the official objective, keep the best point

This class has the same members, so those steps run and are tested on this branch. At merge time,
use core.budget.Budget and delete this file: nothing in solvers/ except entry files and tests may
import it.
"""

from time import perf_counter

import numpy as np

from problem import objective, project


class BudgetLite:
    def __init__(self, param, max_time, frac=1.0, t0=None):
        self.param = param
        self.t0 = perf_counter() if t0 is None else t0
        self.deadline = self.t0 + frac * max_time
        self.best_x, self.best_f, self.best_tag = None, np.inf, None
        self.log = []                       # (elapsed seconds, tag, official objective)

    def elapsed(self):
        return perf_counter() - self.t0

    def remaining(self):
        return self.deadline - perf_counter()

    def expired(self, margin=0.0):
        return self.remaining() <= margin

    def share(self, fraction):
        return _SubBudget(self, perf_counter() + fraction * max(self.remaining(), 0.0))

    def offer(self, x, tag=""):
        return self._offer_before(x, tag, self.deadline)

    def _offer_before(self, x, tag, deadline):
        if perf_counter() >= min(self.deadline, deadline) or not np.all(np.isfinite(x)):
            return np.inf
        xp = project(x, self.param)
        value = objective(xp, self.param)
        if value < self.best_f:
            self.best_x, self.best_f, self.best_tag = xp.copy(), value, tag
        self.log.append((self.elapsed(), tag, value))
        return value


class _SubBudget:
    """An earlier deadline on top of a parent budget; offers go to the parent."""

    def __init__(self, parent, deadline):
        self.parent = parent
        self.deadline = min(deadline, parent.deadline)

    def remaining(self):
        return self.deadline - perf_counter()

    def expired(self, margin=0.0):
        return self.remaining() <= margin

    def share(self, fraction):
        return _SubBudget(self, perf_counter() + fraction * max(self.remaining(), 0.0))

    def offer(self, x, tag=""):
        return self._offer_before(x, tag, self.deadline)

    def _offer_before(self, x, tag, deadline):
        return self.parent._offer_before(x, tag, min(self.deadline, deadline))

    @property
    def best_f(self):
        return self.parent.best_f
