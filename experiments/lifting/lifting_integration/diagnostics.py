"""Record long Huber stage timings and render selected shared convergence viewers."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

import final.lifting as solver
import problem
from experiments.pipelines.convergence_trace import Trace
from experiments.pipelines.paths import COURSE
from visualization.render_trace import render_trace


VIEWERS = {"B_1.npz", "C_1.npz", "D_1.npz"}
SOLVER_NAMES = {"gnc_v5.py": "gnc_v5", "gnc_v5_lbfgsb.py": "gnc_v5 + L-BFGS-B",  # saved runs
                "gnc_pipeline.py": "gnc_v5", "lbfgsb_polish.py": "gnc_v5 + L-BFGS-B"}  # current files


def baseline_scores(path):
    scores = {}
    with path.open(newline="") as source:
        for row in csv.DictReader(source):
            name = SOLVER_NAMES.get(Path(row["solver"]).name)
            if name and row["run"] == "long" and row["status"] == "ok":
                scores.setdefault(row["instance"], []).append((name, float(row["objective"])))
    return scores


def stage_times(budget, report, runtime):
    last_offer = {"initialization": 0., "warmup": 0., "gnc": 0., "lm": 0., "lbfgsb": 0.}
    stages = {
        "init": "initialization", "init (fallback x0)": "initialization",
        "warmup": "warmup", "warmup (squared)": "warmup", "gnc": "gnc",
        "polish lm": "lm", "polish lbfgsb": "lbfgsb",
    }
    for elapsed, tag, _ in budget.log:
        group = stages.get(tag.split(" mu=")[0])
        if group is not None:
            last_offer[group] = elapsed
    times = {}
    prev = 0.
    for group, end in last_offer.items():
        end = max(end, prev)
        times[f"{group}_s"] = end - prev
        prev = end
    upstream = report.get("entry_s", runtime)
    times["upstream_s"] = upstream
    times["upstream_tail_s"] = max(0., upstream - prev)
    for stage, name in (("h/2", "half_height"), ("h/8", "eighth_height"), ("zero", "planar_recovery")):
        times[f"{name}_s"] = next((r["runtime_s"] for r in report.get("recovery", []) if r["stage"] == stage), 0.)
    return times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baselines", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    scores = baseline_scores(args.baselines)
    limit = json.loads((COURSE / "package.json").read_text())["runs"]["long"]
    writer = None
    with (args.output / "stages.csv").open("x", newline="") as output:
        for instance in sorted((COURSE / "public").glob("*.npz")):
            param = problem.load(instance)
            if param.loss != "huber":
                continue
            trace = Trace(instance.name, "gnc_v5 + L-BFGS-B + lifting (20 s diagnostic)") if instance.name in VIEWERS else None
            np.random.seed(0)
            started = perf_counter()
            x, budget = solver.run(param, limit, record=trace.record if trace is not None else None)
            runtime = perf_counter() - started
            assert param.violation(x) == 0
            report = budget.lifting_report
            row = dict(instance=instance.name, objective=problem.objective(x, param),
                       runtime_s=runtime, on_time=runtime <= limit, status=report["status"],
                       incumbent_objective=report.get("incumbent_objective"),
                       lift_objective=report.get("lift_objective"), lift_stop=report.get("lift_stop"),
                       verified_modes=report.get("verified_modes"),
                       cap_s=report.get("cap_s"), remaining_s=report.get("remaining_s"),
                       lifting_total_s=report.get("elapsed_s", 0.),
                       setup_s=report.get("setup_s", 0.), curvature_s=report.get("curvature_s", 0.),
                       lift_s=report.get("lift_s", 0.), validation_s=report.get("validation_s", 0.),
                       **stage_times(budget, report, runtime))
            if writer is None:
                writer = csv.DictWriter(output, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            output.flush()
            print(f"{instance.stem} {report['status']} {runtime:.3f}s, "
                  f"lifting {row['lifting_total_s']:.3f}s, objective {row['objective']:.10g}", flush=True)
            if trace is not None:
                assert np.array_equal(trace.positions[-1], x)
                prefix = args.output / f"{instance.stem}-lifting-long"
                trace.save(prefix.with_suffix(".npz"))
                render_trace(trace, problem, param, prefix.with_suffix(".html"), baselines=scores.get(instance.name, ()))


if __name__ == "__main__":
    main()
