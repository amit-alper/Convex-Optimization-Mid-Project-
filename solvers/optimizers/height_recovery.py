"""Recover a planar solution from a lifted position by tightening height bounds."""

from time import perf_counter

import numpy as np

from core.budget import Budget
from core.derivatives import Model
from problem import huber, objective

from .dimension_lifting import optimize_lifted, score_before
from .lbfgsb import lbfgsb


FINAL_RESERVE_S = 0.015


class PlanarModel(Model):
    def objective(self, x):
        return objective(x, self.param)

    def loss_from_residuals(self, r):
        # Keep the course's arithmetic for the planar recovery score.
        if self.huber:
            return float(np.mean(huber(r, self.delta)))
        return super().loss_from_residuals(r)


class PlanarStageBudget(Budget):
    """Admit only scores completed within this experimental planar stage."""

    def offer_scored(self, x, f, tag="", *, evaluated_at=None):
        if evaluated_at is None:
            evaluated_at = self.t0 + self.elapsed()
        if evaluated_at < self.deadline:
            return super().offer_scored(x, f, tag, evaluated_at=evaluated_at)
        return f


def peak_height(positions):
    return float(np.max(np.abs(positions[:, 2]), initial=0.0))


def rescale_heights(positions, bound):
    """Scale all heights together to fit the cap, preserving the planar coordinates."""
    scaled = positions.copy()
    peak = peak_height(scaled)
    if peak > bound:
        scaled[:, 2] *= bound / peak
        # Guard against multiplication rounding one ulp past the new height bounds.
        np.clip(scaled[:, 2], -bound, bound, out=scaled[:, 2])
    return scaled


def positive_stage(model, positions, bound, label, deadline, *, optimize=None, snapshot=None):
    started = perf_counter()
    result, seed_score, score, evaluations = positions, None, None, 0
    seed_height = None
    stop = "rescaled seed reached deadline"
    if started < deadline:
        seed = rescale_heights(positions, bound)
        scored = score_before(model.objective, seed, deadline)
        if scored is not None:
            seed_score, _ = scored
            seed_height = peak_height(seed)
            optimize = optimize_lifted if optimize is None else optimize
            if snapshot is not None:
                result, score, evaluations, stop = optimize(model, seed, seed_score, deadline, height_limit=bound,
                                                            record=lambda x: snapshot(x, f"Height reduction {label}"))
            else:
                result, score, evaluations, stop = optimize(model, seed, seed_score, deadline, height_limit=bound)
    return result, dict(stage=label, height_bound=bound, incoming_peak_height=peak_height(positions),
                        seed_peak_height=seed_height,
                        final_peak_height=peak_height(result) if score is not None else None,
                        seed_objective=seed_score, objective=score, runtime_s=perf_counter() - started,
                        evaluations=evaluations, stop=stop)


def zero_stage(model, positions, budget, deadline, *, polish=None, snapshot=None):
    started = perf_counter()
    seed_score = score = None
    stop = "zero-height initialization reached deadline"
    if started < deadline:
        planar = positions[:, :2].copy()
        scored = score_before(model.objective, planar, deadline)
        if scored is not None:
            seed_score, evaluated_at = scored
            local = PlanarStageBudget(model, deadline - started, frac=1.0, t0=started)
            if snapshot is not None:
                local.record = lambda x, **_: snapshot(x, "Planar recovery candidate")
            local.offer_scored(planar, seed_score, "zero seed", evaluated_at=evaluated_at)
            polish = lbfgsb if polish is None else polish
            polish(model, planar, local)
            if snapshot is not None:
                local.record_final(local.best_x)
            elapsed, tag, score = min(local.log, key=lambda entry: entry[2])
            if score < budget.best_f:
                budget.offer_scored(local.best_x, score, tag, evaluated_at=started + elapsed)
            stop = "planar L-BFGS-B returned"
    return dict(stage="zero", height_bound=0., incoming_peak_height=peak_height(positions),
                seed_peak_height=0., final_peak_height=0., seed_objective=seed_score, objective=score,
                runtime_s=perf_counter() - started, evaluations=None, stop=stop)


def recover_planar(model, lifted, budget, deadline, *, gradual, polish=None, positive=None, snapshot=None):
    """Run the reviewed recovery schedule and publish only feasible planar scores."""
    height = peak_height(lifted)
    stages = []
    current = lifted
    tracing = {} if snapshot is None else {"snapshot": snapshot}
    if gradual and height > 0:
        positive = positive_stage if positive is None else positive
        # Use absolute cutoffs so that the final 60% is reserved for the zero-height solve.
        schedule_start = perf_counter()
        window = max(0., deadline - schedule_start)
        for label, bound, fraction in (("h/2", height / 2, .20), ("h/8", height / 8, .40)):
            cutoff = schedule_start + window * fraction
            if perf_counter() >= cutoff:
                break
            current, report = positive(model, current, bound, label, cutoff, **tracing)
            stages.append(report)
    stages.append(zero_stage(model, current, budget, deadline, polish=polish, **tracing))
    return stages
