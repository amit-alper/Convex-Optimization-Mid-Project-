"""Pair the separate and fused evaluations and optimization trajectories at fixed work."""

import argparse
from functools import partial
from pathlib import Path
from time import perf_counter_ns, thread_time_ns
from unittest.mock import patch

import numpy as np

import problem
from core.budget import Budget
from core.derivatives import Model
from experiments.optimization_performance.profile_solver import write_csv
from optimizers import lbfgsb as optimizer
from optimizers.height_recovery import PlanarModel
from pipelines.paths import COURSE

from .measure import EvaluationProbe


INSTANCES = ("B_1", "C_1", "D_1")
VARIANTS = ("original", "fused")
MAXITER = 80


def separate(model, x):
    return model.objective(x), model.to_vector(model.gradient(x))


def fused(model, x):
    residuals, difference, length = model.edge_geometry(x)
    score = model.loss_from_residuals(residuals)
    direction = model.unit_directions(difference, length)
    return score, model.to_vector(model.gradient_from_edge_terms(residuals, direction))


def evaluation_timing(model, x, *, calls=80):
    operations = dict(original=partial(separate, model, x), fused=partial(fused, model, x))
    score, gradient = operations["original"]()
    fused_score, fused_gradient = operations["fused"]()
    assert fused_score == score
    np.testing.assert_array_equal(fused_gradient, gradient)
    for repeat in range(6):
        for variant in (VARIANTS if repeat % 2 == 0 else VARIANTS[::-1]):
            evaluate = operations[variant]
            cpu = thread_time_ns()
            started = perf_counter_ns()
            for _ in range(calls):
                evaluate()
            wall_ns = perf_counter_ns() - started
            cpu_ns = thread_time_ns() - cpu
            yield dict(repeat=repeat, variant=variant, calls=calls,
                       wall_us=wall_ns / calls / 1000, cpu_us=cpu_ns / calls / 1000,
                       objective=score, max_gradient_error=0.)


def optimize(model, x, variant):
    budget = Budget(model, np.inf)
    probe = EvaluationProbe(maxiter=MAXITER, save_scores=True)
    with patch.object(optimizer, "minimize", probe.wrap(optimizer.minimize)):
        cpu = thread_time_ns()
        started = perf_counter_ns()
        out = optimizer.lbfgsb(model, x, budget, fused=variant == "fused")
        wall = (perf_counter_ns() - started) * 1e-9
        cpu = (thread_time_ns() - cpu) * 1e-9
    param = model.param
    assert param.violation(out) == 0
    return out, probe, dict(wall_s=wall, cpu_s=cpu, entry_objective=problem.objective(x, param),
                            objective=problem.objective(out, param), **probe.fields())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshots", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    evaluations, optimization = [], []
    for name in INSTANCES:
        param = problem.load(COURSE / "public" / f"{name}.npz")
        with np.load(args.snapshots / f"{name}-20s-positions.npz", allow_pickle=False) as points:
            cases = ("upstream", Model(param), points["lm"]), (
                "recovery", PlanarModel(param), np.ascontiguousarray(points["eighth3d"][:, :2]),
            )
        for stage, model, x in cases:
            evaluations.extend(dict(instance=name, stage=stage, **r) for r in evaluation_timing(model, x))
            for repeat in range(3):
                arms = {}
                for variant in (VARIANTS if repeat % 2 == 0 else VARIANTS[::-1]):
                    out, probe, timing = optimize(model, x, variant)
                    arms[variant] = out, probe
                    optimization.append(dict(instance=name, stage=stage, repeat=repeat, variant=variant, **timing))
                first, separate_probe = arms["original"]
                second, fused_probe = arms["fused"]
                np.testing.assert_array_equal(first, second)
                np.testing.assert_array_equal(separate_probe.scores, fused_probe.scores)
                assert separate_probe.iterations == fused_probe.iterations and separate_probe.attempted == fused_probe.attempted
            print(f"{name} {stage}: exact scores and coordinates in all three paired solves", flush=True)
    write_csv(args.output / "evaluation.csv", evaluations)
    write_csv(args.output / "optimization.csv", optimization)


if __name__ == "__main__":
    main()
