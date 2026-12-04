"""Compare planar escape strategies from one upstream incumbent per matched group."""

import argparse
import csv
from functools import partial
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

import gnc_v5_lbfgsb as upstream
import gnc_v5_lbfgsb_lifting as lifting
import gnc_v5_lbfgsb_short_lifting as short
import problem
from core.budget import Budget
from core.planar import FINAL_RESERVE_S
from optimizers.edge_trust_continuation import edge_trust_continuation
from optimizers.lbfgsb import lbfgsb
from pipelines.benchmark import SEED, git_metadata
from pipelines.paths import COURSE


INSTANCES = ("B_1", "C_1", "D_1")
METHODS = ("lbfgsb", "edge-trust", "dimension-lifting")
LIMITS = {"short": short.OFFICIAL_BUDGET_S, "long": lifting.LONG_BUDGET_S}
ESCAPE_CAPS = {"short": short.ESCAPE_BUDGET_S, "long": lifting.LIFT_CAP_S}
MIN_WINDOWS = {"short": FINAL_RESERVE_S, "long": lifting.MIN_REMAINING_S}
PLAN_FIELDS = ("instance", "run", "repeat", "seed", "budget_s", "escape_cap_s", "fused", "order", "method")
TRIAL_FIELDS = (
    *PLAN_FIELDS, "positions_file", "upstream_s", "upstream_tag", "escape_budget_s", "eligible", "runtime_s", "on_time",
    "feasible", "status", "incumbent_objective", "objective", "gain_pct", "trust_s", "trust_status",
    "git_commit", "git_dirty",
)


def trial_groups(instances, runs, repeats):
    for index, name in enumerate(instances):
        for run in runs:
            for repeat in range(1, repeats + 1):
                offset = (index + repeat - 1) % len(METHODS)
                group = dict(instance=name, run=run, repeat=repeat, seed=SEED, budget_s=LIMITS[run],
                             escape_cap_s=ESCAPE_CAPS[run], fused=run == "short")
                yield group, METHODS[offset:] + METHODS[:offset]


def capture_upstream(param, run):
    if run == "short":
        return short.run_upstream(param)
    return upstream.run(param, LIMITS[run])


def run_arm(model, incumbent, window_s, method, *, run, eligible=None, seed=SEED):
    """Apply the group's decision on a deadline set before any arm setup."""
    started = perf_counter()
    if method not in METHODS:
        raise ValueError(f"unknown escape method {method}")
    budget = Budget(model, window_s, frac=1., t0=started, incumbent=incumbent)
    if eligible is None:
        eligible = window_s >= MIN_WINDOWS[run]
    if not eligible:
        return budget, {"status": "insufficient-time"}, perf_counter() - started

    report = {}
    try:
        np.random.seed(seed)
        fused = run == "short"
        if budget.expired(margin=FINAL_RESERVE_S):
            report["status"] = "setup-cutoff"
        elif method == "edge-trust":
            edge_trust_continuation(budget, report, fused=fused)
        else:
            polish = partial(lbfgsb, fused=fused)
            if method == "lbfgsb":
                def escape(planar, local, _deadline, _report):
                    polish(planar, local.best_x, local)
                    return True

                lifting.finish_planar_escape(model, budget, report, escape, tag=method,
                                            cap_s=None, min_remaining_s=None)
            else:
                finish = short.finish_short_lifting if fused else lifting.finish_lifting
                finish(model, budget, report, polish=polish, cap_s=None, min_remaining_s=None)
    except Exception as error:
        report.update(status="escape-error", error=f"{type(error).__name__}: {error}")
    return budget, report, perf_counter() - started


def benchmark(groups, output, checkout):
    output.mkdir(parents=True, exist_ok=False)
    (output / "positions").mkdir()
    with (
        (output / "trials.csv").open("x", encoding="utf-8", newline="") as stream,
        (output / "stages.jsonl").open("x", encoding="utf-8") as stages,
    ):
        writer = csv.DictWriter(stream, fieldnames=TRIAL_FIELDS)
        writer.writeheader()
        for group, methods in groups:
            name, run, repeat, seed = (group[key] for key in ("instance", "run", "repeat", "seed"))
            param = problem.load(COURSE / "public" / f"{name}.npz")
            np.random.seed(seed)
            x, captured = capture_upstream(param, run)
            if captured is None or captured.best_x is None or param.violation(x) != 0.:
                raise RuntimeError(f"{name} {run} did not produce a feasible upstream incumbent")
            score = param.objective(x)
            if not np.isfinite(score):
                raise RuntimeError(f"{name} {run} did not produce a finite upstream objective")
            handoff = perf_counter()
            upstream_s = handoff - captured.t0
            window = max(0., min(group["escape_cap_s"], captured.deadline - handoff))
            eligible = window >= MIN_WINDOWS[run]
            incumbent = (x, score)
            archive = Path("positions") / f"{name}-{run}-{repeat:02d}.npz"
            positions = {"incumbent": x}
            for order, method in enumerate(methods, 1):
                budget, report, elapsed = run_arm(captured.model, incumbent, window, method, run=run,
                                                  eligible=eligible, seed=seed)
                positions[method] = budget.best_x
                # The start and all replacements have already passed their validation on the clock.
                value = budget.best_f
                row = dict(**group, **checkout, order=order, method=method, positions_file=str(archive),
                           upstream_s=upstream_s, upstream_tag=captured.best_tag, escape_budget_s=window,
                           eligible=eligible, runtime_s=elapsed, on_time=elapsed <= window, feasible=True,
                           status=report["status"],
                           incumbent_objective=score, objective=value,
                           gain_pct=100 * (score - value) / score if score > 0. else None,
                           trust_s=report.get("trust_s"), trust_status=report.get("trust_status"))
                writer.writerow(row)
                stages.write(json.dumps({**group, "method": method, "escape_budget_s": window,
                                         "eligible": eligible, "report": report}, default=np.generic.item) + "\n")
            np.savez_compressed(output / archive, **positions)
            stream.flush()
            stages.flush()
            print(f"{name} {run} repeat {repeat}: upstream {upstream_s:.3f}s, escape cap {window:.3f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", help="new directory for the matched results")
    parser.add_argument("--plan", action="store_true", help="print the trial schedule without running solvers")
    parser.add_argument("--only", nargs="+", choices=INSTANCES, default=INSTANCES)
    parser.add_argument("--run", choices=("short", "long", "both"), default="both")
    parser.add_argument("--repeats", type=int, default=3, help="matched groups per instance and budget")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    runs = tuple(LIMITS) if args.run == "both" else (args.run,)
    groups = trial_groups(dict.fromkeys(args.only), runs, args.repeats)
    if args.plan:
        writer = csv.DictWriter(sys.stdout, fieldnames=PLAN_FIELDS)
        writer.writeheader()
        for group, methods in groups:
            writer.writerows(dict(**group, order=order, method=method) for order, method in enumerate(methods, 1))
    elif args.output is None:
        parser.error("output is required unless --plan is used")
    else:
        benchmark(groups, args.output, git_metadata())


if __name__ == "__main__":
    main()
