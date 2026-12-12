"""Run solver files on the public instances as in grading, and keep their values in a JSON file.

    python -B -m experiments.pipelines.values solvers/final/gnc_pipeline.py --compare docs/values.json
    python -B -m experiments.pipelines.values solvers/baselines/mds_pgd.py solvers/final/gnc_pipeline.py --run short --out results/values.json

Each run uses the course runner (common.runner.run: separate process, one thread, seed 0), like
experiments/pipelines/benchmark.py. Differences from benchmark.py: --jobs runs several trials at once (each on its
own core; keep it well below the number of cores so timings stay honest), --out merges the values into a
JSON file of the form {instance: {run: {solver name: value}}} (the form test_solver.py --compare reads),
and --compare scores each value with the course's points rule (common/points.py) against the other
solvers in a JSON file. The solver name is the file's stem, e.g. gnc_v5.
"""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from experiments.pipelines.paths import COURSE


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("solvers", nargs="+", type=Path, help="solver .py files")
    parser.add_argument("--only", nargs="*", help="instance names, e.g. A_1 or A_1.npz")
    parser.add_argument("--run", choices=("short", "long", "both"), default="both")
    parser.add_argument("--out", type=Path, help="merge the values into this JSON file")
    parser.add_argument("--compare", type=Path, help="JSON file of other solvers' values to score against")
    parser.add_argument("--jobs", type=int, default=4, help="trials run at once (default 4)")
    args = parser.parse_args()

    sys.path.insert(0, str(COURSE))
    import problem
    from common.points import points
    from common.runner import run, value

    budgets = json.loads((COURSE / "package.json").read_text(encoding="utf-8"))["runs"]
    instances = sorted((COURSE / "public").glob("*.npz"))
    if args.only:
        instances = [path for path in instances if path.name in args.only or path.stem in args.only]
    runs = [name for name in ("short", "long") if args.run in (name, "both")]
    trials = [(solver.resolve(), path, name) for solver in args.solvers for path in instances for name in runs]

    def one(trial):
        solver, path, name = trial
        result = run(str(solver), "problem", str(path), budgets[name], root=str(COURSE))
        return trial, result, value(problem, problem.load(path), result)

    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(one, trials))

    others = json.loads(args.compare.read_text(encoding="utf-8")) if args.compare else {}
    out = json.loads(args.out.read_text(encoding="utf-8")) if args.out and args.out.exists() else {}
    print(f"{'solver':22s} {'instance':9s} {'run':5s} {'status':7s} {'time':>6s} {'objective':>14s}"
          + (" points" if others else ""))
    for (solver, path, name), result, objective in results:
        label = solver.stem
        seconds = f"{result['time']:.2f}" if result["time"] is not None else "-"
        shown = f"{objective:14.6e}" if objective is not None else f"{'-':>14s}"
        line = f"{label:22s} {path.name:9s} {name:5s} {result['status']:7s} {seconds:>6s} {shown}"
        rivals = [v for k, v in others.get(path.name, {}).get(name, {}).items() if k != label]
        if rivals:
            line += f" {points(objective, rivals):6.0f}"
        print(line)
        if result["error"]:
            print(result["error"])
        out.setdefault(path.name, {}).setdefault(name, {})[label] = objective
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=1, sort_keys=True), encoding="utf-8")
        print(f"values written to {args.out}")


if __name__ == "__main__":
    main()
