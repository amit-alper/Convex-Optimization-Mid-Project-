"""Loss curves: the submitted solver (all stages, lifting included) against the two course baselines.

One figure per instance type (A-D): one column per public instance, one row per budget (5 s, 20 s).
Each curve is the official objective of the best point the solver has found so far (what it would
return), on a log scale against elapsed time; a dot marks the point each solver returned. Every
curve starts at t = 0 from the supplied starting point x0, which every solver holds before it
computes anything; it drops at the solver's first own point (after its initialization). The grey
band marks the time our solver spends lifting into 3D and recovering a planar point. The suptitle
names the type and the loss of each instance (squared, or Huber with its delta).

A thin bottom row shows the memory each solver uses for solving on each instance: its peak memory
minus that of its import-only control (Python, NumPy, SciPy and the solver's own modules, which
the row's heading lists), as measured by the course runner. The bar is the median over both budgets
and all repeats, and its error bar spans the smallest to the largest of those runs. It comes from the benchmark CSVs of the same run (tables/resources-<tag>-*.csv next to the
folder, or --memory TAG); without import-only controls it shows peak memory instead, and without
CSVs the row is left out.

Input is a folder written by experiments.pipelines.objective_vs_time, as evaluation/run_cluster.sh makes it:
objective-vs-time-{short,long}.csv plus traces/ (the traces give the lifting intervals).

    python -B evaluation/loss_curves.py                  # newest evaluation/results/objective-vs-time-*/
    python -B evaluation/loss_curves.py DIR              # a given folder
    python -B evaluation/loss_curves.py DIR --record     # record missing traces into DIR first, then plot
    python -B evaluation/loss_curves.py DIR --record --only B_1.npz C_1.npz --run short
    python -B evaluation/loss_curves.py DIR --memory wadi-05-32916625-20261212-173607   # memory of another run

Writes DIR/loss-curves/type-<A-D>.png and .pdf. Traces are recorded in-process and recording
costs a little time, so they show the shape of each curve; the official objective, time and memory
come from experiments.pipelines.benchmark (the course runner). Record on a quiet machine: on a loaded one
the solvers' internal deadlines cut stages short.
"""

import argparse
import math
import statistics
import sys
import textwrap
from functools import cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.pipelines import objective_vs_time as ovt  # noqa: E402
from experiments.pipelines.paths import COURSE  # noqa: E402

sys.path.insert(0, str(ROOT / "evaluation"))
import plot as resources  # noqa: E402  (evaluation/plot.py: benchmark CSVs and solving memory)

RESULTS = ROOT / "evaluation" / "results"
SOLVER_FILES = (ROOT / "solver.py", ROOT / "solvers" / "baselines" / "mds_pgd.py",
                ROOT / "solvers" / "baselines" / "levenberg_marquardt.py")

# CSV solver name -> label, color, line style. Same labels and colors as evaluation/plot.py
# (reference categorical palette, slots 1-3); line style is the second cue for the baselines.
SOLVERS = {
    "final (solver.py)": ("Our solver", "#257de0", "-", 2.0),
    "mds_pgd": ("Baseline 1: MDS-MAP + PGD", "#f47230", (0, (4, 2)), 1.6),
    "levenberg_marquardt": ("Baseline 2: LM from x0", "#00b894", (0, (1, 1.5)), 1.8),
}
FAMILIES = {  # from course_package/README.md
    "A": "small, well anchored",
    "B": "large, narrow strip, many wrong distances",
    "C": "very large, U-shaped region, many wrong distances",
    "D": "large, very many wrong distances",
}
# Curve solver name -> solver key in the benchmark CSVs (evaluation/plot.py), and a short name.
MEMORY_KEYS = {"final (solver.py)": "final", "mds_pgd": "mds_pgd", "levenberg_marquardt": "levenberg_marquardt"}
SHORT = {"final (solver.py)": "Ours", "mds_pgd": "MDS-MAP + PGD", "levenberg_marquardt": "LM"}
RUNS = {"short": "5 s budget", "long": "20 s budget"}
TEXT, MUTED, GRID, LIFT = "#191919", "#666666", "#e4e4e4", "#ececec"
NOT_LIFTING = ("Retained planar point", "Attempt skipped")  # closing markers of a lifting attempt
HEADER_IN, FOOTER_IN = 0.55, 0.35  # inches kept for the two title lines and the legend
CURVE_IN, MEMORY_IN = 2.6, 0.95     # height of a curve row and of the memory row


def newest_folder():
    folders = sorted(RESULTS.glob("objective-vs-time-*/"), key=lambda p: p.stat().st_mtime)
    if not folders:
        sys.exit(f"no objective-vs-time-* folder in {RESULTS}: run evaluation/run_cluster.sh, "
                 "or pass a folder with --record")
    return folders[-1]


def record(out, instances, runs):
    """Record any missing trace of the three solvers and (re)score them into the run's CSV."""
    out.mkdir(parents=True, exist_ok=True)
    for run in runs:
        for instance in instances:
            for solver in SOLVER_FILES:
                ovt.record(solver, instance, run, ovt.trace_path(out, solver, instance, run))
        # Score every instance with traces for this run, so earlier recordings stay in the CSV.
        recorded = [i for i in public_instances()
                    if all(ovt.trace_path(out, s, i, run).exists() for s in SOLVER_FILES)]
        rows = ovt.score(SOLVER_FILES, recorded, run, out)
        ovt.write_csv(rows, out / f"objective-vs-time-{run}.csv")
        print(f"scored {len(recorded)} instance(s), {run} budget")


def public_instances():
    return sorted(p.name for p in (COURSE / "public").glob("*.npz"))


@cache
def start_objective(instance):
    """Official objective of the supplied starting point x0, projected: where every solver starts."""
    sys.path.insert(0, str(COURSE))
    import problem

    param = problem.load(COURSE / "public" / instance)
    return float(problem.objective(problem.project(param.x0, param), param))


def load_curves(folder):
    """{(instance, run, solver): [(elapsed_s, best objective so far), ...]} from the run CSVs,
    each starting at (0, objective of x0)."""
    curves = {}
    for run in RUNS:
        path = folder / f"objective-vs-time-{run}.csv"
        if not path.exists():
            continue
        raw = {}
        for r in ovt.read_csv(path):
            if r["solver"] in SOLVERS:
                raw.setdefault((r["instance"], run, r["solver"]), []).append((r["elapsed_s"], r["objective"]))
        for key, points in raw.items():
            points = sorted(points)
            if points[0][0] > 0:
                points.insert(0, (0.0, start_objective(key[0])))
            best, curve = float("inf"), []
            for t, f in points:
                best = min(best, f)
                curve.append((t, best))
            curves[key] = curve
    if not curves:
        sys.exit(f"no objective-vs-time-{{short,long}}.csv with our solver or a baseline in {folder}")
    return curves


def load_memory(folder, tag=None):
    """Memory per (instance, solver) in MB over budgets and repeats, as (median, min, max), from the
    benchmark CSVs of the run: (memory, heading of the memory row), or None without CSVs."""
    tag = tag or folder.name.removeprefix("objective-vs-time-")
    files = sorted((folder.parent / "tables").glob(f"resources-{tag}-*.csv"))
    if not files:
        print(f"no tables/resources-{tag}-*.csv next to {folder}: figures without the memory row")
        return None
    rows = resources.add_solve_memory(resources.read_rows(files))
    solving = all("solve_memory_mb" in r for r in rows if r["solver"] in MEMORY_KEYS.values())
    metric = "solve_memory_mb" if solving else "peak_memory_mb"
    memory, imports = {}, {}
    for curve_name, key in MEMORY_KEYS.items():
        for r in rows:
            if r["solver"] == key:
                memory.setdefault((f"{r['instance']}.npz", curve_name), []).append(r[metric])
                if solving:
                    imports.setdefault(curve_name, []).append(r["import_memory_mb"])
    counts = {len(v) for v in memory.values()}
    runs = f"{max(counts)} run{'s' if max(counts) > 1 else ''} each" if len(counts) == 1 else f"up to {max(counts)} runs"
    memory = {k: (statistics.median(v), min(v), max(v)) for k, v in memory.items()}
    spread = f"bar: median, error bar: min-max of {runs}"
    if solving:
        footprint = ", ".join(f"{SHORT[s]} {statistics.median(v):.0f}" for s, v in imports.items())
        heading = f"Memory used by solving ({spread})  ·  imports not counted: {footprint} MB"
    else:
        heading = f"Peak memory, including the imports of Python, NumPy, SciPy and code ({spread})"
    return memory, heading


def memory_bars(ax, instance, memory, limit, first, heading_lines=1):
    """Horizontal bars of one instance's memory per solver, in the order and colors of the curves."""
    names = list(SOLVERS)
    for k, solver in enumerate(names):
        if (instance, solver) not in memory:
            continue
        value, low, high = memory[instance, solver]
        y = len(names) - 1 - k
        ax.barh(y, value, height=0.62, color=SOLVERS[solver][1], linewidth=0)
        ax.errorbar(value, y, xerr=[[value - low], [high - value]], fmt="none", ecolor=TEXT, elinewidth=0.9,
                    capsize=2.5, capthick=0.9, zorder=3)
        ax.text(high + limit * 0.02, y, f"{value:.0f} MB", va="center", ha="left", fontsize=7.5, color=TEXT)
    ax.set_xlim(0, limit)
    ax.set_ylim(-0.6, len(names) - 0.4)
    ax.set_yticks(range(len(names)), [SHORT[s] for s in reversed(names)] if first else [])
    ax.set_xticks([])
    ax.tick_params(axis="y", length=0, labelsize=7.5, colors=MUTED)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title("\n".join(" " * heading_lines), fontsize=8.5, linespacing=1.3)  # room for the heading


def lifting_spans(folder, instance, run):
    """(start, end) elapsed seconds of each lifting attempt of our solver, from its trace."""
    path = ovt.trace_path(folder, SOLVER_FILES[0], instance, run)
    if not path.exists():
        return []
    from experiments.pipelines.convergence_trace import Trace

    attempts = {}
    for frame in Trace.load(path).lifting:
        attempts.setdefault(frame.attempt, []).append(frame)
    spans = []
    for frames in attempts.values():
        # An attempt that never started (no time left, or skipped) only leaves its closing marker.
        if any(not f.stage.startswith(NOT_LIFTING) for f in frames):
            spans.append((frames[0].elapsed_s, frames[-1].elapsed_s))
    return spans


def loss_line(family, instances):
    """Second suptitle line: the loss of each instance of the type."""
    sys.path.insert(0, str(COURSE))
    import problem

    params = {i: problem.load(COURSE / "public" / i) for i in instances}
    losses = {p.loss for p in params.values()}
    names = {i: i.removesuffix(".npz") for i in params}
    if losses == {"squared"}:
        return "Squared loss on every instance"
    deltas = ", ".join(f"{p.delta:.3g} ({names[i]})" for i, p in params.items() if p.loss == "huber")
    if losses == {"huber"}:
        return f"Huber loss on every instance  ·  δ = {deltas}"
    squared = ", ".join(names[i] for i, p in params.items() if p.loss == "squared")
    return f"Squared loss: {squared}  ·  Huber loss, δ = {deltas}"


def power_label(value, _):
    exponent = math.floor(math.log10(value) + 1e-9)
    mantissa = round(value / 10 ** exponent)
    return f"$10^{{{exponent}}}$" if mantissa == 1 else f"${mantissa}{{\\times}}10^{{{exponent}}}$"


def style(ax, finals):
    """Log y focused on where the curves end: from just below the best final value to 20x the worst,
    so the gap between the returned values is readable; starts above that enter from the top."""
    ax.set_yscale("log")
    if finals:
        ax.set_ylim(min(finals) / 1.6, max(finals) * 20)
    low, high = ax.get_ylim()
    narrow = math.log10(high / low) < 2.5  # few decades: label 1, 2 and 5 times each power of ten
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0) if narrow else (1.0,)))
    ax.yaxis.set_major_formatter(FuncFormatter(power_label))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(True, which="major", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(labelsize=8, colors=MUTED, which="both")


def plot_family(family, folder, curves, out, memory=None):
    instances = sorted({i for i, _, _ in curves if i.startswith(family)})
    runs = [r for r in RUNS if any(k[1] == r and k[0] in instances for k in curves)]
    if not instances or not runs:
        return None
    memory, heading = memory or (None, None)
    with_memory = bool(memory) and any((i, s) in memory for i in instances for s in SOLVERS)
    budgets = {"short": 5.0, "long": 20.0}
    ratios = [CURVE_IN] * len(runs) + ([MEMORY_IN] if with_memory else [])
    height = sum(ratios) + HEADER_IN + FOOTER_IN
    fig, axes = plt.subplots(len(ratios), len(instances), figsize=(3.6 * len(instances), height), squeeze=False,
                             gridspec_kw=dict(height_ratios=ratios))
    lifted = False
    for row, run in enumerate(runs):
        for col, instance in enumerate(instances):
            ax = axes[row, col]
            finals = []
            for start, end in lifting_spans(folder, instance, run):
                ax.axvspan(start, end, color=LIFT, linewidth=0, zorder=0)
                lifted = True
            for solver, (_, color, dash, width) in SOLVERS.items():
                curve = curves.get((instance, run, solver))
                if not curve:
                    continue
                t, f = zip(*curve)
                ax.step(t, f, where="post", color=color, linestyle=dash, linewidth=width, zorder=3)
                finals.append(f[-1])
                ax.plot(t[-1], f[-1], "o", color=color, markersize=5, markeredgecolor="white",
                        markeredgewidth=1, zorder=4)
            style(ax, finals)
            ax.set_xlim(0, budgets[run])
            if row == 0:
                ax.set_title(instance.removesuffix(".npz"), fontsize=10, loc="left", color=TEXT)
            if row == len(runs) - 1:
                ax.set_xlabel("time (s)", fontsize=9, color=MUTED)
            if col == 0:
                ax.set_ylabel(f"{RUNS[run]}\nbest objective so far", fontsize=9, color=MUTED)
    if with_memory:  # one scale for the type, room on the right for the value labels
        limit = 1.3 * max(high for (i, _), (_, _, high) in memory.items() if i in instances)
        # Wrap the heading to the figure: about 15 characters per inch at 8.5 pt, after a 0.9 in margin.
        heading = textwrap.fill(heading, int((fig.get_figwidth() - 0.9) * 15))
        for col, instance in enumerate(instances):
            memory_bars(axes[-1, col], instance, memory, limit, first=col == 0,
                        heading_lines=heading.count("\n") + 1)

    handles = [Line2D([], [], color=c, linestyle=d, linewidth=w, label=label)
               for label, c, d, w in SOLVERS.values()]
    if lifted:
        handles.append(Patch(color=LIFT, label="Our solver lifting into 3D"))
    # Lay the panels out first: tight_layout would otherwise reserve room for the suptitle twice.
    fig.tight_layout(rect=(0, FOOTER_IN / height, 1, 1 - HEADER_IN / height))
    fig.suptitle(f"Type {family}  ·  {FAMILIES[family]}", fontsize=12, color=TEXT,
                 x=0.01, y=1 - 0.08 / height, ha="left", va="top")
    fig.text(0.01, 1 - 0.36 / height, loss_line(family, instances), fontsize=9, color=MUTED, ha="left", va="top")
    if with_memory:
        box = axes[-1, 0].get_position()
        fig.text(box.x0, box.y1 + 0.05 / height, heading, fontsize=8.5, color=MUTED, ha="left", va="bottom",
                 linespacing=1.3)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0), ncol=len(handles),
               frameon=False, fontsize=8.5, handlelength=2.6)
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"type-{family}"
    for suffix in ("png", "pdf"):
        fig.savefig(f"{stem}.{suffix}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return stem


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", nargs="?", type=Path,
                        help="objective-vs-time folder (default: newest in evaluation/results)")
    parser.add_argument("--record", action="store_true", help="record missing traces into the folder first")
    parser.add_argument("--only", nargs="+", metavar="INSTANCE", help="with --record: public instances (default: all)")
    parser.add_argument("--run", choices=("short", "long", "both"), default="both", help="with --record: budget(s)")
    parser.add_argument("--out", type=Path, help="figure folder (default: FOLDER/loss-curves)")
    parser.add_argument("--memory", metavar="TAG", help="memory from tables/resources-TAG-*.csv (default: the folder's tag)")
    args = parser.parse_args()

    if args.record:
        folder = args.folder or RESULTS / "objective-vs-time-local"
        record(folder, args.only or public_instances(), list(RUNS) if args.run == "both" else [args.run])
    else:
        folder = args.folder or newest_folder()
    curves = load_curves(folder)
    memory = load_memory(folder, args.memory)
    out = args.out or folder / "loss-curves"
    for family in FAMILIES:
        stem = plot_family(family, folder, curves, out, memory)
        if stem:
            print(f"wrote {stem}.png and .pdf")


if __name__ == "__main__":
    main()
