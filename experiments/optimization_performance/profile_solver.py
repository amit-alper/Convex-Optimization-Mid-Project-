"""Time the reviewed solver without changing its computation or deadlines."""

import argparse
import cProfile
import csv
from collections import defaultdict
from contextlib import ExitStack
from functools import wraps
import importlib
import json
import os
from pathlib import Path
import resource
import sys
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

import numpy as np
import scipy
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse._compressed import _cs_matrix

import final.lbfgsb_polish as upstream
import final.lifting as solver
import problem
from core.budget import Budget
from core.derivatives import Model
from initialization import rubber_band
from optimizers import dimension_lifting as dim
from optimizers import height_recovery as recovery
from experiments.pipelines.paths import COURSE


lbfgsb = importlib.import_module("optimizers.lbfgsb")
lm = importlib.import_module("optimizers.weighted_lm")
STEPS = {"warmup (squared)": "warmup", "gnc": "gnc", "polish lm": "lm", "polish lbfgsb": "lbfgsb2d"}
EDGE_PARENTS = {"model.edge_terms", "model.residuals", "course.residuals", "lift.value_gradient", "hessian"}
LM_RESIDUALS = {76: "lm.residuals.start", 94: "lm.residuals.trial", 106: "lm.residuals.accepted"}


class Meter:
    def __init__(self, profile):
        self.stage = "pipeline"
        self.parent = "root"
        self.phase_times = defaultdict(int)
        self.measurements = defaultdict(lambda: [0, 0])
        self.profiles = defaultdict(cProfile.Profile) if profile else None
        self.positions = {}

    def scope(self, stage, function, *, capture=False):
        @wraps(function)
        def call(*args, **kwargs):
            prev, self.stage = self.stage, stage
            if self.profiles is not None:
                if prev != "pipeline":
                    self.profiles[prev].disable()
                self.profiles[stage].enable()
            started = perf_counter_ns()
            try:
                result = function(*args, **kwargs)
                if capture and self.profiles is None:
                    self.positions[stage] = (result[0] if isinstance(result, tuple) else result).copy()
                return result
            finally:
                self.phase_times[stage] += perf_counter_ns() - started
                self.stage = prev
                if self.profiles is not None:
                    self.profiles[stage].disable()
                    if prev != "pipeline":
                        self.profiles[prev].enable()
        return call

    def track(self, label, function):
        @wraps(function)
        def call(*args, **kwargs):
            parent = self.parent
            if label == "edge.norm" and parent not in EDGE_PARENTS:
                return function(*args, **kwargs)
            self.parent = label
            started = perf_counter_ns()
            try:
                return function(*args, **kwargs)
            finally:
                duration = perf_counter_ns() - started
                self.parent = parent
                actual = label
                if label == "model.residuals" and parent == "lm.solve":
                    actual = LM_RESIDUALS.get(sys._getframe(1).f_lineno, label)
                record = self.measurements[self.stage, parent, actual]
                record[0] += 1
                record[1] += duration
        return call

    def install(self, patches):
        def replace(obj, name, wrapper):
            patches.enter_context(patch.object(obj, name, wrapper(getattr(obj, name))))

        recipe = upstream.recipe

        def timed_recipe(model, max_time):
            initialize, steps = recipe(model, max_time)
            return self.scope("init", initialize, capture=True), [
                (name, self.scope(STEPS[name], step, capture=True)) for name, step in steps
            ]

        patches.enter_context(patch.object(upstream, "recipe", timed_recipe))
        replace(solver, "finish_lifting", lambda f: self.scope("lifting_total", f))
        for name in ("grounded_height_hessian", "smallest_modes", "verify_modes"):
            replace(dim, name, lambda f: self.scope("curvature", f))
        replace(dim, "optimize_lifted", lambda f: self.scope("lift3d", f, capture=True))
        replace(recovery, "zero_stage", lambda f: self.scope("recover2d", f))
        positive = recovery.positive_stage

        @wraps(positive)
        def timed_positive(model, positions, bound, label, deadline):
            stage = {"h/2": "half3d", "h/8": "eighth3d"}[label]
            return self.scope(stage, positive, capture=True)(model, positions, bound, label, deadline)

        patches.enter_context(patch.object(recovery, "positive_stage", timed_positive))
        if self.profiles is not None:
            return

        def track(obj, name, label):
            replace(obj, name, lambda f: self.track(label, f))

        for name in ("__init__", "objective", "residuals", "edge_terms", "gradient", "jacobian", "to_positions", "to_vector"):
            track(Model, name, f"model.{name}")
        track(rubber_band.SpreadModel, "edge_terms", "model.edge_terms")
        track(problem.Instance, "objective", "course.objective")
        track(problem.Instance, "residuals", "course.residuals")
        track(Budget, "offer", "budget.offer")
        track(Budget, "offer_scored", "budget.offer_scored")
        track(Model, "loss_slope", "model.loss_slope")
        for name in ("positions", "value_gradient"):
            track(dim.LiftedObjective, name, f"lift.{name}")
        for name, label in (("grounded_height_hessian", "hessian"), ("smallest_modes", "eigen"), ("verify_modes", "verify")):
            track(dim, name, label)
        track(dim, "eigsh", "arpack.eigsh")
        for module, label in ((lbfgsb, "minimize.2d"), (dim, "minimize.3d")):
            track(module, "minimize", label)
        track(lm, "weighted_lm", "lm.solve")
        # The recipe holds the original function in a separate imported binding.
        patches.enter_context(patch("final.gnc_pipeline.weighted_lm", lm.weighted_lm))
        patches.enter_context(patch.object(rubber_band, "weighted_lm", lm.weighted_lm))
        patches.enter_context(patch.dict(lm.LINEAR_SOLVERS, cg=self.track("lm.solve_cg", lm.solve_cg)))
        track(lm, "block_jacobi", "lm.block_jacobi")
        track(spla, "cg", "lm.krylov")
        track(sp, "diags", "sparse.diags")
        for name in ("__init__", "_matmul_sparse", "_matmul_vector", "_matmul_multivector"):
            track(_cs_matrix, name, f"sparse.{name}")
        for cls, name, label in ((sp.csr_matrix, "tocsc", "csr_to_csc"), (sp.csc_matrix, "tocsr", "csc_to_csr"),
                                 (sp.dia_matrix, "tocsr", "dia_to_csr"), (sp.coo_matrix, "tocsr", "coo_to_csr")):
            track(cls, name, f"sparse.{label}")
        track(np.linalg, "norm", "edge.norm")


def write_csv(path, rows):
    if not rows:
        return
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(name, limit, output, profile):
    param = problem.load(COURSE / "public" / f"{name}.npz")
    meter = Meter(profile)
    with ExitStack() as patches:
        meter.install(patches)
        np.random.seed(0)
        cpu = process_time_ns()
        started = perf_counter_ns()
        x, budget = solver.run(param, limit)
        wall = (perf_counter_ns() - started) * 1e-9
        cpu = (process_time_ns() - cpu) * 1e-9
    score = problem.objective(x, param)
    assert param.violation(x) == 0 and np.isclose(score, budget.best_f, rtol=1e-12, atol=0.)
    prefix = output / f"{name}-{limit:g}s"
    if profile:
        for stage, profiler in meter.profiles.items():
            profiler.dump_stats(f"{prefix}-{stage}.prof")
    else:
        np.savez_compressed(f"{prefix}-positions.npz", **meter.positions, final=x)
    report = budget.lifting_report.copy()
    Path(f"{prefix}-lifting.json").write_text(json.dumps(report, indent=2, default=np.generic.item))
    context = dict(instance=name, budget_s=limit)
    summary = dict(**context, nodes=param.n, edges=len(param.dist), objective=score, runtime_s=wall, cpu_s=cpu,
                   maxrss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                   on_time=wall <= limit, lifting=report["status"])
    stages = [dict(**context, stage=stage, wall_s=ns * 1e-9) for stage, ns in meter.phase_times.items()]
    details = [dict(**context, stage=stage, parent=parent, operation=op, calls=calls, inclusive_s=ns * 1e-9)
               for (stage, parent, op), (calls, ns) in sorted(meter.measurements.items())]
    print(f"{name} {limit:g}s {wall:.3f}s cpu={cpu:.3f}s {report['status']} objective={score:.11g}", flush=True)
    return summary, stages, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cprofile", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    environment = dict(affinity=sorted(os.sched_getaffinity(0)), numpy=np.__version__, scipy=scipy.__version__)
    (args.output / "environment.json").write_text(json.dumps(environment, indent=2))
    limits = json.loads((COURSE / "package.json").read_text())["runs"]
    summaries, stages, details = [], [], []
    for name in ("B_1", "C_1", "D_1"):
        for limit in limits.values():
            summary, phases, metrics = run(name, limit, args.output, args.cprofile)
            summaries.append(summary)
            stages.extend(phases)
            details.extend(metrics)
    write_csv(args.output / "runs.csv", summaries)
    write_csv(args.output / "stages.csv", stages)
    write_csv(args.output / "calls.csv", details)


if __name__ == "__main__":
    main()
