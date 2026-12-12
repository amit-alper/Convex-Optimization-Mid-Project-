"""Shared pieces for experiment scripts: paths, solver names and colors, runs, and plots.

Every experiment folder has the same layout:

    experiments/NN-name/
        README.md    question, then per part: process, outputs, result; then the conclusion
        run.py       runs every part (--only PART for one, --plot-only to redraw)
        <part>.py    one part each: measure() writes tables, plot() draws figures
    results/NN-name/
        tables/      numbers: CSV and Markdown
        figures/     pictures: PNG, each titled with the experiment, process, and budget

Run with `python -B experiments/NN-name/run.py` from the repository root; `--plot-only` redraws
the figures from the saved tables.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COURSE = ROOT / "course_package"
SOLVERS = ROOT / "solvers"
PUBLIC = COURSE / "public"
for path in (COURSE, SOLVERS, ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

BUDGETS = json.loads((COURSE / "package.json").read_text(encoding="utf-8"))["runs"]   # short 5, long 20

# Colors: the reference categorical palette in fixed slot order; a solver keeps its color everywhere.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
TEXT, TEXT_2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
RED = "#ec4647"

# key: (display name, what it does, color)
SOLVER_INFO = {
    "trusted_mds_lm": ("Ours: trusted MDS + LM", "trusted MDS start, LM on the official objective", BLUE),
    "mds_pgd": ("Baseline 1: MDS + PGD", "course baseline: MDS-MAP start, projected gradient descent", ORANGE),
    "levenberg_marquardt": ("Baseline 2: LM from x0", "course baseline: Levenberg-Marquardt from the random x0", AQUA),
    "mds_lm": ("Ablation: MDS + LM", "baseline MDS start, LM (no trust)", YELLOW),
    "trust_recycle": ("Ours: trust recycling", "trusted MDS, weighted LM cycles, official LM polish", MAGENTA),
}


def solver_name(key):
    return SOLVER_INFO[key][0]


def solver_color(key):
    return SOLVER_INFO[key][2]


def load(name):
    """Load a public instance by short name, e.g. 'C_1'."""
    import problem
    return problem.load(PUBLIC / f"{name}.npz")


# Solver keys used in saved tables -> solver file under solvers/ (keys keep their original names).
SOLVER_FILES = {
    "mds_pgd": "baselines/mds_pgd.py",
    "levenberg_marquardt": "baselines/levenberg_marquardt.py",
    "pgd": "baselines/pgd.py",
    "mds_lm": "research/mds_lm.py",
    "trusted_mds_lm": "research/trusted_mds_lm.py",
    "trust_recycle": "research/trust_recycle.py",
    "gnc_v5": "final/gnc_pipeline.py",
    "gnc_v5_lbfgsb": "final/lbfgsb_polish.py",
    "gnc_v5_lbfgsb_combined_lifting": "final/combined_solver.py",
}


def solver_file(solver_key):
    """Path of the solver file for a saved-table key, e.g. 'mds_pgd' -> solvers/baselines/mds_pgd.py."""
    return SOLVERS / SOLVER_FILES[solver_key]


def run_in_course_runner(solver_key, instance, budget):
    """Run a solver file (see SOLVER_FILES) exactly as the grader does; return (projected x or None, objective, status)."""
    import problem
    from common.runner import run, value

    param = load(instance)
    result = run(str(solver_file(solver_key)), "problem", str(PUBLIC / f"{instance}.npz"), budget, root=str(COURSE))
    objective = value(problem, param, result)
    if objective is None:
        return None, None, result["status"]
    return problem.project(result["x"], param), objective, result["status"]


def folder(script_file):
    """(experiment folder, tables folder, figures folder) for a run.py; outputs live in results/<group>/NN-name/."""
    base = Path(script_file).resolve().parent
    output = ROOT / "results" / base.relative_to(ROOT / "experiments")
    tables, figures = output / "tables", output / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    return base, tables, figures


def run_parts(run_file, parts):
    """Entry point of an experiment's run.py: run each part's main(), or only those given by --only.

    Other flags (such as --plot-only) are passed on to every part.
    """
    import argparse
    import importlib.util

    parser = argparse.ArgumentParser(description=sys.modules["__main__"].__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=parts, help="run only these parts")
    parser.add_argument("--plot-only", action="store_true", help="redraw figures from saved tables")
    args, rest = parser.parse_known_args()
    rest += ["--plot-only"] if args.plot_only else []
    base = Path(run_file).resolve().parent
    for part in args.only or parts:
        print(f"== {base.name}: {part}", flush=True)
        spec = importlib.util.spec_from_file_location(f"{base.name}.{part}", base / f"{part}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.main(rest)


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


BENCHMARK_TABLE = ROOT / "results" / "starts" / "03-benchmark-and-layouts" / "tables" / "benchmark.csv"


def benchmark_objectives(path=BENCHMARK_TABLE):
    """{(instance, run, solver_key): objective} from a experiments.pipelines.benchmark CSV (run: short or long)."""
    values = {}
    for row in read_csv(path):
        key = Path(row["solver"].replace("\\", "/")).stem
        if row["objective"]:
            values[(Path(row["instance"]).stem, row["run"], key)] = float(row["objective"])
    return values


def best_baseline(values, instance, run):
    """The lower objective of the two course baselines on one instance and budget."""
    return min(values[(instance, run, "mds_pgd")], values[(instance, run, "levenberg_marquardt")])


# --- plotting -------------------------------------------------------------------------------------

def style(ax):
    """Recessive axes: light grid behind the data, no top/right frame, secondary text color."""
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)


def titled_figure(experiment, subtitle, ncols=1, nrows=1, size=(10, 4.5)):
    """A figure whose title names the experiment and whose subtitle says what process made it."""
    fig, axes = plt.subplots(nrows, ncols, figsize=size, squeeze=False, facecolor=SURFACE)
    fig.suptitle(experiment, x=0.01, ha="left", fontsize=13, fontweight="bold", color=TEXT)
    fig.text(0.01, 0.935, subtitle, ha="left", va="top", fontsize=9.5, color=TEXT_2, wrap=True)
    return fig, axes


def save(fig, path, top=0.84):
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def grouped_bars(ax, groups, series, reference=None, reference_label=None, ylabel=""):
    """Bars per group (x) and series (color). series: list of (label, color, values aligned to groups)."""
    count = len(series)
    width = 0.8 / count
    positions = np.arange(len(groups))
    for index, (label, color, values) in enumerate(series):
        offset = (index - (count - 1) / 2) * width
        ax.bar(positions + offset, values, width * 0.92, color=color, label=label, zorder=2)
    if reference is not None:
        ax.axhline(reference, color=TEXT, linewidth=1.0, linestyle="--", zorder=3)
        if reference_label:
            ax.annotate(reference_label, (len(groups) - 0.5, reference), textcoords="offset points",
                        xytext=(0, 4), ha="right", fontsize=8.5, color=TEXT)
    ax.set_xticks(positions, groups)
    ax.set_ylabel(ylabel)
    style(ax)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=TEXT, ncols=min(count, 3), loc="upper left",
              bbox_to_anchor=(0, -0.12))


def layout_panel(ax, param, x, title, highlight=None, highlight_label=None, node_values=None,
                 node_label=None):
    """Sensor positions (dots), anchors (black diamonds), optional highlighted edges (red)."""
    if highlight is not None and highlight.any():
        segments = x[param.edges[highlight]]
        ax.add_collection(LineCollection(segments, colors=RED, linewidths=0.4, alpha=0.6, zorder=1,
                                         label=highlight_label))
    if node_values is None:
        ax.scatter(x[param.free, 0], x[param.free, 1], s=4, color=BLUE, zorder=2, label="sensors")
    else:
        from matplotlib.colors import LinearSegmentedColormap
        shades = LinearSegmentedColormap.from_list("strain", ["#c6dbf5", "#5b9be6", "#0b2f66"])
        points = ax.scatter(x[:, 0], x[:, 1], s=5, c=node_values, cmap=shades, vmin=0, vmax=1,
                            edgecolors="none", zorder=2)
        colorbar = ax.figure.colorbar(points, ax=ax, fraction=0.03, pad=0.01)
        colorbar.set_label(node_label or "", fontsize=8.5, color=TEXT)
        colorbar.ax.tick_params(labelsize=8, colors=TEXT_2)
    ax.scatter(*param.anchor_pos.T, marker="D", s=28, color=TEXT, edgecolors=SURFACE, linewidths=0.8,
               zorder=3, label="anchors")
    ax.set_title(title, fontsize=9.5, color=TEXT, loc="left")
    ax.set_aspect("equal")
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    style(ax)
    ax.grid(False)
