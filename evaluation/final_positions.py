"""Final sensor positions: the two course baselines against the submitted solver (lifting included).

For the first public instance of each type (A_1, B_1, C_1, D_1) this draws one row of panels, one per
solver, with the positions the solver returned. Each solver runs through the course runner, as in
grading: a fresh process, one CPU thread, seed 0. The positions are projected as the grader projects
them. Each panel is titled with the solver's name and the official objective of those positions,
which is the instance's own loss: squared, or Huber with the instance's delta.

    python -B evaluation/final_positions.py                     # 20 s budget, all four instances
    python -B evaluation/final_positions.py --run short         # 5 s budget
    python -B evaluation/final_positions.py --only B_1.npz      # one instance
    python -B evaluation/final_positions.py --rerun             # run the solvers again, ignore saved positions

Writes evaluation/results/final-positions-<run>/<instance>.pdf, one per instance, and saves the
returned positions in positions-<instance>.npz in the same folder. A later call plots the saved
positions without running the solvers again, unless --rerun is given.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
COURSE = ROOT / "course_package"
RESULTS = ROOT / "evaluation" / "results"
INSTANCES = ("A_1.npz", "B_1.npz", "C_1.npz", "D_1.npz")

# Key -> solver file, panel label, color. Same labels and colors as evaluation/loss_curves.py and
# evaluation/plot.py. Baselines first, our solver last (rightmost panel).
SOLVERS = {
    "mds_pgd": (ROOT / "solvers" / "baselines" / "mds_pgd.py", "Baseline 1: MDS-MAP + PGD", "#f47230"),
    "levenberg_marquardt": (ROOT / "solvers" / "baselines" / "levenberg_marquardt.py",
                            "Baseline 2: LM from x0", "#00b894"),
    "final": (ROOT / "solver.py", "Our solver", "#257de0"),
}
RUNS = {"short": "5 s budget", "long": "20 s budget"}
TEXT, MUTED, FRAME = "#191919", "#666666", "#c8c8c8"


def load_problem():
    if str(COURSE) not in sys.path:
        sys.path.insert(0, str(COURSE))
    import problem

    return problem


def run_solvers(problem, param, instance, budget):
    """Run every solver once through the course runner. Key -> projected positions, or None if invalid."""
    from common.runner import run, value

    positions = {}
    for key, (path, label, _) in SOLVERS.items():
        print(f"{instance.name}: {label} ...", flush=True)
        result = run(path, "problem", instance, budget, root=COURSE)
        if value(problem, param, result) is None:
            print(f"  status {result['status']} {result['error']}".rstrip(), file=sys.stderr)
            positions[key] = None
            continue
        positions[key] = problem.project(result["x"], param)  # the grader scores the projected point
        print(f"  objective {problem.objective(positions[key], param):.6g}  ({result['time']:.2f} s)")
    return positions


def load_or_run(problem, param, instance, budget, cache, rerun):
    """Saved positions when present (and for the same budget), else run the solvers and save them."""
    if cache.exists() and not rerun:
        saved = np.load(cache)
        if float(saved["budget"]) == budget and all(key in saved for key in SOLVERS):
            print(f"{instance.name}: using saved positions in {cache}")
            return {key: (saved[key] if saved[key].size else None) for key in SOLVERS}
    positions = run_solvers(problem, param, instance, budget)
    np.savez(cache, budget=budget, **{key: (x if x is not None else np.empty(0)) for key, x in positions.items()})
    return positions


def short_number(value, digits=3):
    """Round to `digits` significant digits; small or large values as a power of ten (mathtext)."""
    if value == 0:
        return "0"
    exponent = math.floor(math.log10(abs(value)))
    if -2 <= exponent < 3:
        return f"{value:.{max(digits - 1 - exponent, 0)}f}"
    mantissa = value / 10 ** exponent
    if round(mantissa, digits - 1) >= 10:  # 9.996e-5 rounds to 1.00e-4
        mantissa, exponent = mantissa / 10, exponent + 1
    return rf"${mantissa:.{digits - 1}f} \times 10^{{{exponent}}}$"


def loss_name(param):
    if param.loss == "huber":
        return f"Huber loss, δ = {param.delta:.3g}"
    return "squared loss"


def make_figure(problem, param, instance, positions, run):
    dense = param.n > 500
    fig, axes = plt.subplots(1, len(SOLVERS), figsize=(3.1 * len(SOLVERS), 3.75))
    for ax, (key, (_, label, color)) in zip(axes, SOLVERS.items()):
        x = positions[key]
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.03, 1.03)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.add_patch(plt.Rectangle((0, 0), 1, 1, fill=False, edgecolor=FRAME, linewidth=0.8, zorder=0))
        if x is None:
            ax.set_title(f"{label}\nno valid solution", fontsize=10, color=TEXT, linespacing=1.5)
            continue
        loss = short_number(problem.objective(x, param))
        ax.set_title(f"{label}\nloss {loss}", fontsize=10, color=TEXT, linespacing=1.5)
        ax.scatter(*x[param.free, :2].T, s=2.5 if dense else 14, color=color, linewidths=0,
                   alpha=0.75 if dense else 0.9, zorder=1, rasterized=dense)
        ax.scatter(*x[param.anchor, :2].T, s=38, marker="D", color=TEXT, edgecolors="white",
                   linewidths=0.8, zorder=2)

    title = f"{instance.stem.replace('_', '')}  ·  {param.n:,} nodes  ·  {loss_name(param)}  ·  {RUNS[run]}"
    fig.suptitle(title, fontsize=11, color=TEXT, y=0.99)
    handles = [Line2D([], [], linestyle="", marker="o", markersize=4, color=MUTED, label="Sensor"),
               Line2D([], [], linestyle="", marker="D", markersize=5, color=TEXT, label="Anchor")]
    fig.legend(handles=handles, loc="lower center", ncols=2, frameon=False, fontsize=9, labelcolor=MUTED)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95), w_pad=1.5)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", choices=RUNS, default="long", help="course time limit (default: long, 20 s)")
    parser.add_argument("--only", nargs="+", choices=INSTANCES, default=INSTANCES, metavar="INSTANCE",
                        help=f"instances to draw (default: {' '.join(INSTANCES)})")
    parser.add_argument("--out", type=Path, help="output folder (default: evaluation/results/final-positions-<run>)")
    parser.add_argument("--rerun", action="store_true", help="run the solvers even if positions are saved")
    args = parser.parse_args()

    problem = load_problem()
    budget = json.loads((COURSE / "package.json").read_text(encoding="utf-8"))["runs"][args.run]
    out = args.out or RESULTS / f"final-positions-{args.run}"
    out.mkdir(parents=True, exist_ok=True)
    for name in args.only:
        instance = COURSE / "public" / name
        param = problem.load(instance)
        positions = load_or_run(problem, param, instance, budget, out / f"positions-{instance.stem}.npz", args.rerun)
        fig = make_figure(problem, param, instance, positions, args.run)
        fig.savefig(out / f"{instance.stem}.pdf", dpi=300)
        plt.close(fig)
        print(f"wrote {out / f'{instance.stem}.pdf'}")


if __name__ == "__main__":
    main()
