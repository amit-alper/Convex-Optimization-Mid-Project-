"""Experiment 06: do perturb-and-repolish branches from the converged layout beat lifting per second?

    python -B experiments/06-late-branch-perturbation/run.py                       # every part
    python -B experiments/06-late-branch-perturbation/run.py --only incumbents     # one part
    python -B experiments/06-late-branch-perturbation/run.py --plot-only           # redraw from tables

Parts, in order: incumbents (sequential: incumbent, lifting baseline, solo branch timings),
branches (parallel branch sweep), analysis (tables and figures). See README.md in this folder.
"""

import argparse

import settings


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=("incumbents", "branches", "analysis"), help="run one part")
    parser.add_argument("--plot-only", action="store_true", help="only the analysis part")
    parser.add_argument("--instances", nargs="+", default=settings.INSTANCES)
    parser.add_argument("--seeds", type=int, default=16, help="branches per variant and instance")
    parser.add_argument("--workers", type=int, default=10, help="processes for the branch sweep")
    args = parser.parse_args()
    parts = ["analysis"] if args.plot_only else [args.only] if args.only else ["incumbents", "branches", "analysis"]

    if "incumbents" in parts:
        import incumbents
        incumbents.measure(args.instances)
    if "branches" in parts:
        import branches
        branches.measure(args.seeds, args.workers, args.instances)
    if "analysis" in parts:
        import analysis
        analysis.report()


if __name__ == "__main__":
    main()
