"""Presentation figures from primary course-runner measurements."""
import itertools
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, SymLogNorm
from matplotlib.ticker import MaxNLocator
import numpy as np

INK = "#14273c"
MUTED = "#52667a"
GRID = "#dbe4ed"
PAPER = "#fcfdff"
BLUE = "#16668f"
BROWN = "#9b4b30"
GRAY = "#bdd0de"


def configure():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.labelcolor": INK,
        "text.color": INK, "xtick.color": MUTED, "ytick.color": INK,
        "axes.titlesize": 13, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.facecolor": PAPER, "axes.facecolor": PAPER,
        "savefig.facecolor": PAPER, "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.dpi": 240, "axes.edgecolor": GRID,
    })


def headline(fig, title, subtitle):
    fig.text(.055, .965, title, fontsize=22, fontweight="bold", ha="left", va="top")
    fig.text(.057, .895, subtitle, fontsize=10.6, color=MUTED, ha="left", va="top")


def save(fig, out, name):
    for suffix in ("pdf", "png"):
        fig.savefig(out / f"{name}.{suffix}")
    plt.close(fig)


def objectives(out, pairs, arms, labels, budgets, instances):
    controls = arms[:-1]
    matrix = {(p["instance"], p["run"], p["control"]): p["relative_improvement_pct"]
              for p in pairs if p["method"] == "combined"}
    palette = LinearSegmentedColormap.from_list("objective", [BROWN, "#f8fafc", BLUE])
    palette.set_bad("#ecf0f4")
    norm = SymLogNorm(linthresh=.1, linscale=.65, vmin=-100, vmax=100)
    fig, axes = plt.subplots(1, 2, figsize=(12.3, 7.0))
    fig.subplots_adjust(left=.085, right=.925, bottom=.135, top=.752, wspace=.18)
    headline(fig, "Final solver objective improvement",
             "Percentage reduction versus each control, per instance. Positive values favor the final solver.")
    short_labels = ("MDS-MAP\n+ PGD", "LM\nfrom x0", "Original\nGNC-v5", "GNC +\nL-BFGS-B")
    for ax, (run, seconds) in zip(axes, budgets.items()):
        data = np.array([[matrix[i, run, a] if matrix[i, run, a] is not None else np.nan
                         for a in controls] for i in instances])
        image = ax.imshow(np.ma.masked_invalid(data), cmap=palette, norm=norm, aspect="auto")
        ax.text(0, 1.104, f"{seconds}-second budget", transform=ax.transAxes,
                va="bottom", ha="left", fontsize=13, fontweight="bold")
        ax.set_xticks(range(len(controls)), short_labels)
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(instances)), [name.removesuffix(".npz") for name in instances])
        if ax is not axes[0]:
            ax.tick_params(labelleft=False)
        ax.tick_params(axis="both", length=0, pad=4)
        for col in range(1, len(controls)):
            ax.axvline(col-.5, color="white", linewidth=1.)
        for row in range(1, len(instances)):
            ax.axhline(row-.5, color="white", linewidth=2 if row % 3 == 0 else .7)
        for r, c in itertools.product(range(len(instances)), range(len(controls))):
            value = data[r, c]
            label = "—" if np.isnan(value) else f"{value:+.2f}%" if abs(value) >= .005 else "0.00%"
            rgb = np.asarray(palette(norm(value))[:3]) if not np.isnan(value) else np.ones(3)
            linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb+.055)/1.055)**2.4)
            color = "white" if float(linear @ [0.2126, 0.7152, 0.0722]) < .22 else INK
            ax.text(c, r, label, ha="center", va="center", fontsize=9, color=color,
                    fontweight="bold" if c == len(controls)-1 else "normal")
        for spine in ax.spines.values():
            spine.set_visible(False)
    scale_axis = fig.add_axes([.945, .215, .012, .52])
    scale = fig.colorbar(image, cax=scale_axis, ticks=(-100, -10, -1, 0, 1, 10, 100))
    scale.ax.set_yticklabels(["−100", "−10", "−1", "0", "1", "10", "100"])
    fig.text(.057, .063, "Scale is symmetric logarithmic. Gains are displayed to two decimal places.", color=MUTED, fontsize=9)
    fig.text(.057, .034, "Primary course-runner measurements • 12 public instances • Final solver at 4944b15",
             color=MUTED, fontsize=9)
    save(fig, out, "objective-improvement")


def outcomes(out, stats, arms, labels, budgets):
    figures = {(r["run"], r["control"]): r for r in stats if r["method"] == "combined"}
    fig, axes = plt.subplots(1, 2, figsize=(12.1, 4.7))
    fig.subplots_adjust(left=.19, right=.96, bottom=.232, top=.72, wspace=.14)
    headline(fig, "Official objective outcomes",
             "Final solver versus each control, across 12 independently timed cases per budget")
    colors = (BLUE, GRAY, BROWN, "#e6e9ed")
    categories = ("wins", "ties", "losses", "both_invalid")
    for column, (ax, (run, seconds)) in enumerate(zip(axes, budgets.items())):
        ax.set_title(f"{seconds}-second budget", loc="left", pad=10)
        ax.set_axisbelow(True)
        ax.xaxis.grid(True, color=GRID, linewidth=.65)
        for i, arm in enumerate(arms[:-1]):
            p = figures[run, arm]
            left = 0
            for category, color in zip(categories, colors):
                size = p[category]
                if size:
                    ax.barh(i, size, left=left, height=.62, color=color, edgecolor=PAPER, linewidth=1)
                    ax.text(left+size/2, i, str(size), ha="center", va="center",
                            fontweight="bold", color="white" if category in {"wins","losses"} else INK)
                left += size
        ax.set_yticks(range(4), [labels[a] for a in arms[:-1]])
        ax.set_ylim(3.65, -.65)
        if column:
            ax.tick_params(labelleft=False)
        ax.tick_params(left=False)
        ax.set_xlim(0, 12)
        ax.set_xticks(range(0, 13, 3))
        ax.set_xlabel("Public instances")
        ax.spines["left"].set_visible(False)
    from matplotlib.patches import Patch
    entries = [Patch(color=color, label=label) for color, label in zip(colors, ["Win", "Tie", "Loss", "Both invalid"])]
    shown = entries if any(p["both_invalid"] for p in figures.values()) else entries[:3]
    fig.legend(handles=shown, loc="lower right", bbox_to_anchor=(.956, .025), ncol=len(shown), frameon=False)
    fig.text(.056, .056, "Course tie tolerance 0.01%.", color=MUTED, fontsize=9)
    save(fig, out, "course-outcomes")


def resources(out, rows, arms, labels, budgets):
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 6.4))
    fig.subplots_adjust(left=.21, right=.965, bottom=.143, top=.81, wspace=.16, hspace=.42)
    headline(fig, "Solver runtime and peak memory",
             "Each small dot is a public instance. The filled circle marks the median of valid runs.")
    rng = np.random.default_rng(0)
    max_rss = max(float(p["peak_memory_mb"]) for p in rows if p["status"] == "ok")
    for column, (run, seconds) in enumerate(budgets.items()):
        for row_number, (field, label) in enumerate((("runtime_s", "Solver wall time (s)"),
                                                       ("peak_memory_mb", "Sampled peak RSS (MiB)"))):
            ax = axes[row_number, column]
            if row_number == 0:
                ax.set_title(f"{seconds}-second budget", loc="left", pad=9)
                ax.axvline(seconds, color=MUTED, linewidth=1, linestyle=(0, (4, 3)), alpha=.76)
                ax.set_xlim(-seconds*.015, seconds*1.04)
            else:
                ax.set_xlim(0, max_rss*1.10)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
            ax.set_xlabel(label)
            ax.xaxis.grid(True, color=GRID, linewidth=.65)
            ax.set_axisbelow(True)
            for i, arm in enumerate(arms):
                samples = [float(p[field]) for p in rows if p["run"] == run and
                           p["arm"] == arm and p["status"] == "ok" and p[field]]
                if not samples:
                    continue
                color = BLUE if arm == "combined" else MUTED
                ax.hlines(i, min(samples), max(samples), color=color, alpha=.31, linewidth=2)
                jitter = rng.uniform(-.135, .135, size=len(samples))
                ax.scatter(samples, i+jitter, s=13, color=color, alpha=.52, linewidths=0, zorder=3)
                ax.scatter(statistics.median(samples), i, s=58, color=color, marker="o",
                           linewidths=.9, edgecolors=PAPER, zorder=4)
            ax.set_yticks(range(len(arms)), [labels[arm] for arm in arms])
            ax.set_ylim(len(arms)-.5, -.5)
            ax.get_yticklabels()[-1].set_fontweight("bold")
            ax.get_yticklabels()[-1].set_color(BLUE)
            if column:
                ax.tick_params(labelleft=False)
            ax.tick_params(left=False)
            ax.spines["left"].set_visible(False)
    fig.text(.057, .035, "The dashed line marks the official time limit. Measurements include the whole timed solver call.",
             color=MUTED, fontsize=9)
    save(fig, out, "runtime-memory")


def make_plots(out, rows, pairs, stats, arms, labels, budgets, instances):
    configure()
    out.mkdir(exist_ok=True)
    objectives(out, pairs, arms, labels, budgets, instances)
    outcomes(out, stats, arms, labels, budgets)
    resources(out, rows, arms, labels, budgets)
