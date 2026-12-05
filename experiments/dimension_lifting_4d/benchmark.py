"""One sequential 10-second 3D/4D pair per archived planar incumbent."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
from time import perf_counter, thread_time

import numpy as np
import scipy

import gnc_v5_lbfgsb_lifting as integrated
import problem
from core.budget import Budget
from core.derivatives import Model
from optimizers import dimension_lifting as height
from pipelines.paths import COURSE

from .lift import prepare_4d

INPUTS = Path(__file__).with_name("incumbents")
PLAN = (("B_1", (3, 4)), ("C_1", (4, 3)), ("D_1", (3, 4)))
WINDOW = 10.


def run_arm(model, x, score, dimensions):
    captures = {}
    diagnostics = {}
    builder = height.prepare_lift if dimensions == 3 else prepare_4d

    def optimize(planar, seed, value, cutoff):
        t0 = perf_counter()
        result = height.optimize_lifted(planar, seed, value, cutoff)
        diagnostics["bounded_optimizer_s"] = perf_counter() - t0
        captures.update(seed=seed, bounded=result[0])
        return result

    def prepare(planar, incumbent, value, cutoff, report):
        modes, lifted = builder(planar, incumbent, value, cutoff, report, optimize=optimize)
        diagnostics["modes"] = [dict(rayleigh=m.rayleigh, finite_difference=m.finite_difference,
                                     eigen_residual=m.eigen_residual, verified=m.verified) for m in modes]
        return modes, lifted

    np.random.seed(0)
    cpu_started = thread_time()
    started = perf_counter()
    budget = Budget(model, WINDOW, frac=1., t0=started, incumbent=(x, score))
    report = {}
    integrated.finish_lifting(model, budget, report, prepare=prepare)
    elapsed, cpu = perf_counter() - started, thread_time() - cpu_started
    report.update(diagnostics, dimensions=dimensions, elapsed_wall_s=elapsed, thread_cpu_s=cpu,
                  on_time=elapsed <= WINDOW, violation=model.param.violation(budget.best_x),
                  final_objective=model.param.objective(budget.best_x))
    if report["violation"] != 0 or report["final_objective"] != budget.best_f or budget.best_f > score:
        raise ValueError("Invalid official planar incumbent")
    # Score saved states outside the escape timer as an independent check.
    for label, positions in captures.items():
        h = positions[model.free, 2:]
        value = model.param.objective(positions)
        recorded = report["lift_seed_objective" if label == "seed" else "lift_objective"]
        if not np.isclose(value, recorded, rtol=1e-12, atol=0):
            raise ValueError(f"{label} rescoring mismatch")
        if label == "seed" and not value < score:
            raise ValueError("Seed did not descend from the planar incumbent")
        if (not np.isfinite(positions).all() or np.any(positions[model.anchor, 2:] != 0) or
                not np.array_equal(positions[model.anchor, :2], model.param.anchor_pos) or
                np.any(positions[:, :2] < 0) or np.any(positions[:, :2] > 1) or
                np.max(np.abs(h)) > height.HEIGHT_LIMIT):
            raise ValueError(f"Infeasible {label} geometry")
        report[label + "_geometry"] = dict(objective=value, height_norm=np.linalg.norm(h),
                                            radial_peak=np.max(np.linalg.norm(h, axis=1)),
                                            coordinate_peak=np.max(np.abs(h)),
                                            singular_values=np.linalg.svd(h, compute_uv=False).tolist())
    captures["retained"] = budget.best_x
    return report, captures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new archive directory")
    output = parser.parse_args().output
    threads = {key: os.getenv(key) for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                                "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")}
    affinity = sorted(os.sched_getaffinity(0))
    if len(affinity) != 1 or set(threads.values()) != {"1"}:
        parser.error("Pin one CPU and source experiments/lbfgsb_polish/environment.sh")
    output.mkdir(parents=True, exist_ok=False)
    cases = {}
    hashes = {}
    for name, _ in PLAN:
        param = problem.load(COURSE / "public" / f"{name}.npz")
        source = INPUTS / f"{name}.npz"
        hashes[name] = hashlib.sha256(source.read_bytes()).hexdigest()
        with np.load(source, allow_pickle=False) as saved:
            x, score = saved["x"], float(saved["objective"])
        if param.violation(x) != 0 or param.objective(x) != score or not np.isfinite(score):
            raise ValueError(f"Invalid saved incumbent for {name}")
        cases[name] = Model(param), x, score
    environment = dict(revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                       python=platform.python_version(), scipy=scipy.__version__, numpy=np.__version__,
                       platform=platform.platform(), cpu=affinity, threads=threads, inputs_sha256=hashes,
                       budget_s=WINDOW, plan=PLAN)
    (output / "environment.json").write_text(json.dumps(environment, indent=2) + "\n")
    with (output / "trials.jsonl").open("x") as stream:
        for name, arms in PLAN:
            for dimension in arms:
                report, states = run_arm(*cases[name], dimension)
                stem = f"{name}-{dimension}d"
                np.savez_compressed(output / f"{stem}.npz", **states)
                stream.write(json.dumps(dict(instance=name, **report), default=np.generic.item) + "\n")
                stream.flush()
                print(stem, report["status"], report["final_objective"], report["elapsed_wall_s"], flush=True)


if __name__ == "__main__":
    main()
