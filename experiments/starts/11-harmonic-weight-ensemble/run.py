"""Experiment 11: does an ensemble of random-weight rubber-band starts improve the result?

    python -B experiments/starts/11-harmonic-weight-ensemble/run.py                  # every part
    python -B experiments/starts/11-harmonic-weight-ensemble/run.py --only sweep     # one part
    python -B experiments/starts/11-harmonic-weight-ensemble/run.py --plot-only      # redraw from the tables

Parts: sweep (converged upstream for every start), lifting (full 20 s solver for the best starts),
analysis (tables and figures from the two CSVs). See README.md in this folder.
"""

import argparse

import settings  # noqa: F401  (single-thread setup before NumPy loads)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=("sweep", "lifting", "analysis"), help="run one part")
    parser.add_argument("--plot-only", action="store_true", help="only the analysis part")
    parser.add_argument("--instances", nargs="+", default=settings.INSTANCES)
    parser.add_argument("--sigmas", nargs="+", type=float, default=settings.SIGMAS)
    parser.add_argument("--k", type=int, default=32, help="seeds per arm")
    parser.add_argument("--repeats", type=int, default=3, help="repeats of the reviewed start (sigma 0)")
    parser.add_argument("--lift-reps", type=int, default=2, help="repeats of each timed 20 s run")
    parser.add_argument("--workers", type=int, default=8, help="processes for the sweep")
    parser.add_argument("--lift-workers", type=int, default=4, help="processes for the timed 20 s runs")
    args = parser.parse_args()
    parts = ["analysis"] if args.plot_only else [args.only] if args.only else ["sweep", "lifting", "analysis"]

    if "sweep" in parts:
        import sweep
        sweep.measure(args.instances, args.sigmas, args.k, args.repeats, args.workers)
    if "lifting" in parts:
        import lifting
        lifting.measure(args.lift_reps, args.lift_workers)
    if "analysis" in parts:
        import analysis
        analysis.report()


if __name__ == "__main__":
    main()
