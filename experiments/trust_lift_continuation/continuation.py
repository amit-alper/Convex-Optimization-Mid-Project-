"""Matched trust and height continuation from one verified lifted seed."""

from dataclasses import dataclass
from functools import partial
from time import perf_counter, thread_time

import numpy as np
from scipy.optimize import OptimizeResult, minimize

import gnc_v5_lbfgsb_lifting as integrated
from core.budget import Budget
from core.trust import edge_trust
from optimizers import dimension_lifting as height, height_recovery as recovery
from optimizers.lbfgsb import lbfgsb
from problem import huber


TRUST_SHARE = 0.20


class TrustedLiftedObjective(height.LiftedObjective):
    """Mean edge-weighted course loss on the original 3D box."""

    def __init__(self, model, weights):
        super().__init__(model)
        self.weights = np.asarray(weights, dtype=float)
        if (self.weights.shape != (model.n_edges,) or not np.all(np.isfinite(self.weights))
                or np.any(self.weights <= 0) or np.any(self.weights > 1)):
            raise ValueError("Expected a positive trust multiplier at most one for every edge")

    def value_gradient(self, positions):
        model = self.model
        residuals, differences, lengths = model.edge_geometry(positions)
        loss = huber(residuals, model.delta) if model.huber else 0.5 * residuals * residuals
        value = float(np.mean(self.weights * loss))
        slope = self.weights * model.loss_slope(residuals)
        coefficients = np.divide(slope, lengths, out=np.zeros_like(lengths), where=lengths > 0)
        gradient = model.incidence.T @ (coefficients[:, None] * differences / model.n_edges)
        return value, self.vector(gradient)


@dataclass(frozen=True)
class Start:
    incumbent: np.ndarray
    incumbent_value: float
    seed: np.ndarray
    seed_value: float
    bounds: tuple[float, float]


@dataclass(frozen=True)
class WorkCaps:
    lift: int
    half: int
    eighth: int
    zero: int

    @property
    def checkpoint(self):
        return int(TRUST_SHARE * self.lift)


class EvaluationCapReached(Exception):
    """End even an unfinished L-BFGS-B line search at the work cap."""


@dataclass
class EvaluationCounter:
    minimizer: object
    cap: int | None
    calls: int = 0
    completed: int = 0
    capped: bool = False

    def run(self, evaluate, vector, **options):
        def bounded(candidate):
            if self.cap is not None and self.calls >= self.cap:
                raise EvaluationCapReached
            self.calls += 1
            result = evaluate(candidate)
            self.completed += 1
            return result

        try:
            return self.minimizer(bounded, vector, **options)
        except EvaluationCapReached:
            self.capped = True
            return OptimizeResult(message="fixed evaluation cap")


def optimize_checkpoint(objective, seed, deadline, counter):
    """Keep the best feasible point in the first phase's own objective."""
    best, best_value = seed, np.inf
    completed = 0
    longest = 0.

    def evaluate(vector):
        nonlocal best, best_value, completed, longest
        started = perf_counter()
        if started + longest + height.RETURN_RESERVE_S >= deadline:
            raise height.DeadlineReached
        positions = objective.positions(vector)
        if perf_counter() >= deadline:
            raise height.DeadlineReached
        value, gradient = objective.value_gradient(positions)
        finished = perf_counter()
        completed += 1
        if finished >= deadline:
            raise height.DeadlineReached
        longest = max(longest, finished - started)
        if value < best_value and np.isfinite(value) and np.all((objective.bounds.lb <= vector)
                                                              & (vector <= objective.bounds.ub)):
            best, best_value = positions, value
        return value, gradient

    stop = "lifting deadline"
    if perf_counter() + height.RETURN_RESERVE_S < deadline:
        try:
            result = counter.run(evaluate, objective.vector(seed), method="L-BFGS-B", jac=True,
                                 bounds=objective.bounds,
                                 options={"ftol": np.finfo(float).eps, "gtol": 1e-10,
                                          "maxiter": 10**9, "maxfun": 10**9})
            stop = str(result.message)
        except height.DeadlineReached:
            pass
    return best, None if not np.isfinite(best_value) else best_value, completed, stop


def split_lift(model, start, window, deadline, report, frames, *, trusted, caps, minimizer):
    """Restart at the allocated checkpoint with a freshly scored unweighted state."""
    started = perf_counter()
    checkpoint_deadline = min(deadline, started + TRUST_SHARE * window)
    graph_cpu = 0.
    objective = None
    if not trusted:
        objective = height.LiftedObjective(model)
    elif perf_counter() + height.RETURN_RESERVE_S < checkpoint_deadline:
        cpu = thread_time()
        weights = np.sqrt(edge_trust(model.param))
        graph_cpu = thread_time() - cpu
        if perf_counter() + height.RETURN_RESERVE_S < checkpoint_deadline:
            objective = TrustedLiftedObjective(model, weights)
    report["graph_trust_cpu_s"] = graph_cpu

    prefix = EvaluationCounter(minimizer, None if caps is None else caps.checkpoint)
    cpu = thread_time()
    if objective is None:
        checkpoint, value, completed, stop = start.seed, None, 0, "trust checkpoint cutoff"
    else:
        checkpoint, value, completed, stop = optimize_checkpoint(objective, start.seed, checkpoint_deadline, prefix)
    report["checkpoint"] = dict(optimized_objective=value, weighted=isinstance(objective, TrustedLiftedObjective),
                                peak_height=recovery.peak_height(checkpoint), cpu_s=thread_time() - cpu,
                                evaluations=completed, attempts=prefix.calls, stop=stop)
    frames["checkpoint"] = checkpoint

    # Unused checkpoint time does not enlarge the restored phase's allowance.
    restored_deadline = min(deadline, perf_counter() + (1 - TRUST_SHARE) * window)
    cpu = thread_time()
    scored = height.score_before(model.objective, checkpoint, restored_deadline)
    report["checkpoint"]["objective"] = None if scored is None else scored[0]
    remaining = EvaluationCounter(minimizer, None if caps is None else caps.lift - caps.checkpoint)
    if scored is None or not np.isfinite(scored[0]):
        lifted, value, completed, stop = start.seed, start.seed_value, 0, "unweighted score cutoff"
    else:
        lifted, value, completed, stop = height.optimize_lifted(
            model, checkpoint, scored[0], restored_deadline, minimizer=remaining.run,
        )
    report["restored"] = dict(objective=value, peak_height=recovery.peak_height(lifted),
                              cpu_s=thread_time() - cpu, evaluations=completed,
                              attempts=remaining.calls, stop=stop)
    frames["restored"] = lifted
    return lifted


def recover_with_bounds(model, lifted, bounds, budget, window, deadline, *, caps, minimizer):
    """Run the reviewed recovery steps using the shared archived height bounds."""
    started = perf_counter()
    reports = []
    allocations = (None, None, None) if caps is None else (caps.half, caps.eighth, caps.zero)
    for label, bound, share, cap in zip(("h/2", "h/8"), bounds, (.20, .40), allocations[:2], strict=True):
        cutoff = min(deadline, started + share * window)
        if perf_counter() >= cutoff:
            break
        probe = EvaluationCounter(minimizer, cap)
        optimize = partial(height.optimize_lifted, minimizer=probe.run)
        lifted, stage = recovery.positive_stage(model, lifted, bound, label, cutoff, optimize=optimize)
        stage["attempts"] = probe.calls
        reports.append(stage)
    probe = EvaluationCounter(minimizer, allocations[2])
    cutoff = min(deadline, started + window)
    stage = recovery.zero_stage(model, lifted, budget, cutoff, polish=partial(lbfgsb, minimizer=probe.run))
    stage.update(evaluations=probe.completed, attempts=probe.calls, capped=probe.capped)
    reports.append(stage)
    return reports


def run_arm(model, start, *, trusted, caps=None, window_s=np.inf, minimizer=minimize):
    """Run an isolated escape and publish only an official planar improvement."""
    if caps is None and not np.isfinite(window_s):
        raise ValueError("Supply either fixed evaluation caps or a finite escape window")
    entered, cpu = perf_counter(), thread_time()
    budget = Budget(model, window_s, frac=1., t0=entered, incumbent=(start.incumbent, start.incumbent_value))
    report, frames = {}, {}

    def escape(planar, local, deadline, details):
        begins = perf_counter()
        available = max(0., deadline - begins)
        lift_window = height.LIFT_SHARE * available
        lifted = split_lift(planar, start, lift_window, begins + lift_window, details, frames,
                            trusted=trusted, caps=caps, minimizer=minimizer)
        details["recovery"] = recover_with_bounds(
            planar, lifted, start.bounds, local, (1 - height.LIFT_SHARE) * available, deadline,
            caps=caps, minimizer=minimizer,
        )
        return True

    integrated.finish_planar_escape(model, budget, report, escape, cap_s=window_s,
                                    min_remaining_s=integrated.MIN_REMAINING_S, tag="trust lift")
    report.update(cpu_s=thread_time() - cpu, runtime_s=perf_counter() - entered)
    if caps is not None:
        report.update(cap_s=None, remaining_s=None)
    return budget.best_x, report, frames
