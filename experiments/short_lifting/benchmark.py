"""Compare three 5-second escape strategies from one captured upstream incumbent per group."""

import argparse
import csv
from importlib import import_module
from math import isfinite
from pathlib import Path
from time import perf_counter

import numpy as np

import gnc_v5_lbfgsb_short_lifting as short
import problem
from core.budget import Budget
from gnc_v5_lbfgsb_lifting import finish_planar_escape
from optimizers.height_recovery import FINAL_RESERVE_S
from optimizers.lbfgsb import lbfgsb
from pipelines.benchmark import SEED, git_metadata
from pipelines.paths import COURSE


METHODS = ("lbfgsb", "convexification", "short-lifting")
TIMINGS = ("setup_s", "curvature_s", "lift_s", "h/2_s", "h/8_s", "zero_s", "validation_s")
FIELDS = (
    "instance", "repeat", "order", "seed", "method", "incumbent_file", "upstream_s",
    "escape_budget_s", "runtime_s", "on_time", "feasible", "status", "incumbent_objective",
    "objective", "gain_pct", "verified_modes", "lift_evaluations", *TIMINGS,
    "convexification_adapter", "git_commit", "git_dirty",
)


def load_step(spec):
    module, separator, name = spec.partition(":")
    if not separator or not module or not name:
        raise ValueError("expected a convexification adapter as module:callable")
    step = getattr(import_module(module), name)
    if not callable(step):
        raise ValueError(f"{spec} is not callable")
    return step


def ordinary(model, x, budget):
    lbfgsb(model, x, budget)


def run_arm(upstream, window_s, method, *, convexification):
    """Start an independent timer and budget, with the same fixed incumbent for each arm."""
    started = perf_counter()
    budget = Budget(upstream.model, window_s, frac=1.0, t0=started)
    budget.offer_scored(upstream.best_x, upstream.best_f, "incumbent", evaluated_at=started)
    report = {"status": "escape-error"}
    if method == "short-lifting":
        short.finish_short_lifting(budget.model, budget, report)
    else:
        step = ordinary if method == "lbfgsb" else convexification

        def escape(planar, local, _deadline, _report):
            if not local.expired():
                candidate = step(planar, local.best_x.copy(), local)
                if candidate is not None and not local.expired():
                    local.offer(candidate, method)
            return True

        finish_planar_escape(budget.model, budget, report, escape, cap_s=short.ESCAPE_BUDGET_S,
                             min_remaining_s=FINAL_RESERVE_S, tag=method)
    return budget.best_x, report, perf_counter() - started


def benchmark(instances, repeats, convexification, output, checkout):
    output.mkdir(parents=True, exist_ok=False)
    (output / "incumbents").mkdir()
    with (output / "trials.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for index, (path, param) in enumerate(instances):
            for repeat in range(repeats):
                np.random.seed(SEED)
                incumbent, upstream = short.run_upstream(param)
                handoff = perf_counter()
                if upstream is None or upstream.best_x is None or param.violation(incumbent) != 0:
                    raise RuntimeError(f"{path.name} did not produce a feasible upstream incumbent")
                upstream_s = handoff - upstream.t0
                window_s = max(0.0, min(short.ESCAPE_BUDGET_S, upstream.deadline - handoff))
                objective = param.objective(incumbent)
                if not isfinite(objective):
                    raise RuntimeError(f"{path.name} did not produce a finite upstream objective")
                archive = Path("incumbents") / f"{path.stem}-{repeat + 1:02d}.npz"
                np.savez(output / archive, x=incumbent, objective=objective, upstream_s=upstream_s,
                         escape_budget_s=window_s, seed=SEED)

                offset = (index + repeat) % len(METHODS)
                methods = METHODS[offset:] + METHODS[:offset]
                for order, method in enumerate(methods, start=1):
                    np.random.seed(SEED)
                    x, report, elapsed = run_arm(upstream, window_s, method, convexification=convexification)
                    feasible = param.violation(x) == 0
                    value = param.objective(x) if feasible else None
                    gain = 100 * (objective - value) / objective if feasible and objective > 0 else None
                    timings = {key: report.get(key) for key in TIMINGS}
                    for stage in report.get("recovery", []):
                        timings[f"{stage['stage']}_s"] = stage["runtime_s"]
                    writer.writerow({
                        "instance": path.name, "repeat": repeat + 1, "order": order, "seed": SEED,
                        "method": method, "incumbent_file": str(archive), "upstream_s": upstream_s,
                        "escape_budget_s": window_s, "runtime_s": elapsed, "on_time": elapsed <= window_s,
                        "feasible": feasible, "status": report["status"], "incumbent_objective": objective,
                        "objective": value, "gain_pct": gain, "verified_modes": report.get("verified_modes"),
                        "lift_evaluations": report.get("lift_evaluations"), **timings, **checkout,
                    })
                    stream.flush()
                print(f"{path.name} repeat {repeat + 1}: upstream {upstream_s:.3f}s, escape cap {window_s:.3f}s",
                      flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for trials.csv and matched incumbents")
    parser.add_argument("--convexification", required=True, metavar="MODULE:CALLABLE",
                        help="planar convexification step accepting (model, x, budget)")
    parser.add_argument("--only", nargs="+", metavar="INSTANCE", help="public instance filenames")
    parser.add_argument("--repeats", type=int, default=3, help="matched groups per instance (default: 3)")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    try:
        convexification = load_step(args.convexification)
    except (ValueError, ImportError, AttributeError) as error:
        parser.error(str(error))

    available = {path.name: path for path in sorted((COURSE / "public").glob("*.npz"))}
    names = list(dict.fromkeys(args.only)) if args.only else list(available)
    instances = []
    for name in names:
        if name not in available:
            parser.error(f"unknown public instance {name}")
        path = available[name]
        param = problem.load(path)
        if param.loss == "huber" and param.q == 2:
            instances.append((path, param))
        elif args.only:
            parser.error(f"{name} must be a planar Huber instance")
    if not instances:
        parser.error("no planar Huber instances found")
    checkout = {**git_metadata(), "convexification_adapter": args.convexification}
    benchmark(instances, args.repeats, convexification, args.output, checkout)


if __name__ == "__main__":
    main()
