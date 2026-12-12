"""Budget: the deadline of a run, and the best projected point seen so far.

The grader gives nothing for a late return, so every step checks `expired()`, and the solver returns
`best_x`: the projected point with the lowest graded objective that any step offered (not necessarily
the last one). `share(fraction)` gives a sub-step its own, earlier deadline.

record(x, iteration=, elapsed_s=) (experiments/pipelines/convergence_trace.py) is optional. When it is given,
offered points are recorded on a geometric schedule (offers 0, 1, 2, 3, 4, 5, 7, 9, ...); the solver
records its final point with `record_final`.
"""

from math import ceil
from time import perf_counter

import numpy as np

from problem import project


TIME_FRACTION = 0.85     # internal deadline: return by 0.85 max_time


class Budget:
    def __init__(self, model, max_time, frac=TIME_FRACTION, t0=None, verbose=False, record=None, *,
                 incumbent=None):
        """Start a clock, optionally inheriting a validated (point, score) as the baseline."""
        self.model = model
        self.t0 = perf_counter() if t0 is None else t0
        self.deadline = self.t0 + frac * max_time
        self.best_x, self.best_f, self.best_tag = None, np.inf, None
        if incumbent is not None:
            x, score = incumbent
            if not np.isfinite(score):
                raise ValueError("The inherited incumbent must have a finite score")
            self.best_x, self.best_f, self.best_tag = x.copy(), score, "incumbent"
        self.log = []                   # (elapsed seconds, tag, graded objective of the offered point)
        self.verbose = verbose
        self.recipe_error = None
        self.record = record
        self._offers = self._last_recorded = 0
        self._next_snapshot = 0

    def elapsed(self):
        return perf_counter() - self.t0

    def remaining(self):
        return self.deadline - perf_counter()

    def expired(self, margin=0.0):
        return self.remaining() <= margin

    def share(self, fraction):
        """A budget for a sub-step: it expires after `fraction` of the time left now (or at this
        budget's deadline), and forwards on-time offers to this budget."""
        return SubBudget(self, perf_counter() + fraction * max(self.remaining(), 0.0))

    def offer(self, x, tag=""):
        """Project and score x before this budget's cutoff, returning inf on a missed cutoff."""
        return self._offer_before(x, tag, self.deadline)

    def _offer_before(self, x, tag, deadline):
        cutoff = min(self.deadline, deadline)
        if perf_counter() >= cutoff:
            return np.inf
        if not np.all(np.isfinite(x)):
            self.log.append((self.elapsed(), tag, np.inf))
            return np.inf
        xp = project(x, self.model.param)
        if perf_counter() >= cutoff:
            return np.inf
        value = self.model.objective(xp)
        evaluated_at = perf_counter()
        if evaluated_at >= cutoff:
            return np.inf
        return self.offer_scored(xp, value, tag, evaluated_at=evaluated_at)

    def offer_scored(self, x, f, tag="", *, evaluated_at=None, force_record=False):
        """Publish a feasible point scored before the cutoff, using the perf_counter timestamp."""
        evaluated_at = perf_counter() if evaluated_at is None else evaluated_at
        if not evaluated_at < self.deadline:
            return np.inf
        if np.isfinite(f) and f < self.best_f:
            self.best_x, self.best_f, self.best_tag = x.copy(), f, tag
        elapsed = evaluated_at - self.t0
        self.log.append((elapsed, tag, f))
        if self.verbose:
            print(f"  [{elapsed:6.2f}s] {tag:28s} f = {f:.6e}   best = {self.best_f:.6e}")
        if self.record is not None:
            wants_stage = getattr(type(self.record), "wants_stage", None)
            if (force_record or self._offers == self._next_snapshot
                    or wants_stage is not None and wants_stage(self.record, tag)):
                self._record_snapshot(x, self._offers, elapsed, tag)
                self._last_recorded, self._next_snapshot = self._offers, ceil(1.25 * self._offers) or 1
        self._offers += 1
        return f

    def _record_snapshot(self, x, iteration, elapsed, stage):
        record_stage = getattr(type(self.record), "record_stage", None)
        if record_stage is None:
            self.record(x, iteration=iteration, elapsed_s=elapsed)
        else:
            record_stage(self.record, x, iteration=iteration, elapsed_s=elapsed, stage=stage)

    def record_final(self, x):
        """Record the returned point once, if a recorder is attached."""
        if self.record is not None:
            self._record_snapshot(x, max(self._offers, self._last_recorded + 1), self.elapsed(), "Returned solution")


class SubBudget:
    """A shorter deadline on top of a parent budget; offers go to the parent."""

    def __init__(self, parent, deadline):
        self.parent = parent
        self.model = parent.model
        self.deadline = min(deadline, parent.deadline)
        self.verbose = parent.verbose

    def elapsed(self):
        return self.parent.elapsed()

    def remaining(self):
        return self.deadline - perf_counter()

    def expired(self, margin=0.0):
        return self.remaining() <= margin

    def share(self, fraction):
        return SubBudget(self, perf_counter() + fraction * max(self.remaining(), 0.0))

    def offer(self, x, tag=""):
        return self._offer_before(x, tag, self.deadline)

    def _offer_before(self, x, tag, deadline):
        return self.parent._offer_before(x, tag, min(self.deadline, deadline))

    def offer_scored(self, x, f, tag="", *, evaluated_at=None):
        evaluated_at = perf_counter() if evaluated_at is None else evaluated_at
        if not evaluated_at < self.deadline:
            return np.inf
        return self.parent.offer_scored(x, f, tag, evaluated_at=evaluated_at)

    @property
    def best_f(self):
        return self.parent.best_f


class QuietBudget:
    """The deadline of another budget without its offers: for solvers run on an auxiliary problem
    (e.g. initialization/rubber_band.spread), whose points must not be scored as graded points.
    With no parent it never expires."""

    def __init__(self, parent=None):
        self.parent = parent

    def expired(self, margin=0.0):
        return self.parent is not None and self.parent.expired(margin)

    def share(self, fraction):
        return QuietBudget(None if self.parent is None else self.parent.share(fraction))

    def offer(self, x, tag=""):
        return None
