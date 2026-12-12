"""Measure existing operations at saved solver points with fixed amounts of work."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import tracemalloc

import numpy as np
import scipy.sparse as sp

import problem
from core.derivatives import Model
from optimizers.dimension_lifting import LiftedObjective
from optimizers.height_recovery import PlanarModel
from experiments.pipelines.paths import COURSE

from .profile_solver import write_csv


def measure(function, calls=60, repetitions=5):
    function()
    timings = []
    for _ in range(repetitions):
        started = perf_counter_ns()
        for _ in range(calls):
            function()
        timings.append((perf_counter_ns() - started) / calls / 1000)
    # Run separately so allocation tracing does not affect the timings.
    tracemalloc.start()
    tracemalloc.reset_peak()
    result = function()
    live, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del result
    return dict(median_us=median(timings), min_us=min(timings), max_us=max(timings), live_bytes=live, peak_bytes=peak)


def operations(param, planar, lifted):
    model = Model(param)
    recovery = PlanarModel(param)
    objective = LiftedObjective(model)
    first, second = param.edges.T
    diff2d = model.incidence @ planar
    diff3d = model.incidence @ lifted
    vector2d, vector3d = model.to_vector(planar), objective.vector(lifted)
    jacobian = model.jacobian(planar)
    weights = model.huber_weights(model.residuals(planar))
    weighted = sp.diags(weights) @ jacobian
    transpose = jacobian.T

    return {
        "model.objective2d": lambda: model.objective(planar),
        "course.objective2d": lambda: recovery.objective(planar),
        "model.gradient2d": lambda: model.gradient(planar),
        "model.residuals2d": lambda: model.residuals(planar),
        "model.edge_terms2d": lambda: model.edge_terms(planar),
        "lift.value_gradient3d": lambda: objective.value_gradient(lifted),
        "edge.course_displacement2d": lambda: planar[first] - planar[second],
        "edge.csr_displacement2d": lambda: model.incidence @ planar,
        "edge.csr_displacement3d": lambda: model.incidence @ lifted,
        "edge.norm2d": lambda: np.linalg.norm(diff2d, axis=1),
        "edge.norm3d": lambda: np.linalg.norm(diff3d, axis=1),
        "model.positions2d": lambda: model.to_positions(vector2d, planar),
        "model.vector2d": lambda: model.to_vector(planar),
        "lift.positions3d": lambda: objective.positions(vector3d),
        "lm.build_jacobian": lambda: model.jacobian(planar),
        "lm.weight_jacobian": lambda: sp.diags(weights) @ jacobian,
        "lm.normal_csr": lambda: (transpose @ weighted).tocsr(),
        "lm.weighted_to_csc": weighted.tocsc,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshots", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = []
    for name in ("B_1", "C_1", "D_1"):
        param = problem.load(COURSE / "public" / f"{name}.npz")
        with np.load(args.snapshots / f"{name}-20s-positions.npz", allow_pickle=False) as points:
            for label, function in operations(param, points["lm"], points["lift3d"]).items():
                rows.append(dict(instance=name, operation=label, **measure(function)))
    write_csv(args.output, rows)


if __name__ == "__main__":
    main()
