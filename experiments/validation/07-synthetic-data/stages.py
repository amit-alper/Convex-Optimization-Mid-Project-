"""07 Stages (M1): where does the time go as the network grows?

probe.py (the reviewed solver in a fresh process, one thread) on seed 0 of every suite configuration at
5 s and 20 s. From the budget log: when initialization, the squared warm-up, GNC and polishing ended,
how many GNC rounds ran and whether GNC reached mu = 1, and the lift status. A stage that ends late
or a lift that is skipped at 5,000 nodes is where a speed-up would pay.

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/validation/07-synthetic-data/run.py --only stages   # about 9 minutes
    python -B experiments/validation/07-synthetic-data/run.py --only stages --plot-only
"""

import argparse
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.common import (  # noqa: E402
    AQUA, BLUE, MAGENTA, ORANGE, TEXT, YELLOW, folder, read_csv, save, style, titled_figure, write_csv,
)

import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

_spec = importlib.util.spec_from_file_location("suite", Path(__file__).with_name("suite.py"))
suite = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(suite)

BUDGETS = (5.0, 20.0)
STAGES = ("init", "warmup", "gnc", "polish", "lift")
STAGE_COLORS = dict(zip(STAGES, ("#8a8f98", YELLOW, BLUE, AQUA, MAGENTA)))
FIELDS = ("name", "config", "budget", "seconds", "objective", "lift", "gnc_rounds", "gnc_reached_mu_1") + tuple(
    f"{s}_end" for s in STAGES) + ("rmse_over_R", "nodes_off_by_R")


def measure(tables, prefixes):
    rows = []
    names = [n for n in suite.suite_names(prefixes) if n.endswith("-s0")]
    for name in names:
        for budget in BUDGETS:
            result = suite.run_probe(name, budget)
            row = {k: result.get(k, "") for k in FIELDS}
            row.update(name=name, config=suite.config_of(name)[0])
            rows.append(row)
            write_csv(tables / "stages.csv", rows, FIELDS)
            print(f"  {name:<12} {budget:>4g} s  {result['seconds']:5.2f} s  lift {result['lift']:<20} "
                  + " ".join(f"{s} {result.get(f'{s}_end', '')}" for s in STAGES), flush=True)


def markdown(rows):
    lines = ["| config | budget | returned (s) | init ends | warm-up ends | GNC ends | GNC rounds (mu = 1?) "
             "| polish ends | lift ends | lift status |", "|---|---:|---:|---:|---:|---:|---|---:|---:|---|"]
    for r in sorted(rows, key=lambda r: (float(r["budget"]), suite.sort_key(r["config"]))):
        cells = [r.get(f"{s}_end", "") for s in STAGES]
        reached = "yes" if r["gnc_reached_mu_1"] == "True" else "no"
        lines.append(f"| {r['config']} | {float(r['budget']):g} s | {float(r['seconds']):.2f} | {cells[0]} | "
                     f"{cells[1]} | {cells[2]} | {r['gnc_rounds']} ({reached}) | {cells[3]} | {cells[4]} | {r['lift']} |")
    return "\n".join(lines) + "\n"


def plot(rows, figures):
    fig, axes = titled_figure(
        "07  Stages: when each stage of the reviewed solver ends, by network size",
        "Process: probe.py in a fresh process, one thread, seed 0 of each configuration. Each bar runs from the "
        "start; a segment ends when the stage's last point was offered; black tick: the solver returned. Squared loss (A) has no warm-up or GNC.",
        ncols=2, size=(15, 6.0))
    for ax, budget in zip(axes[0], BUDGETS):
        mine = sorted((r for r in rows if float(r["budget"]) == budget), key=lambda r: suite.sort_key(r["config"]))
        for y, r in enumerate(mine):
            previous = 0.0
            for stage in STAGES:
                end = r.get(f"{stage}_end", "")
                if end == "":
                    continue
                end = float(end)
                ax.barh(y, end - previous, left=previous, color=STAGE_COLORS[stage], height=0.7, zorder=2)
                previous = max(previous, end)
            ax.plot([float(r["seconds"])] * 2, [y - 0.45, y + 0.45], color=TEXT, linewidth=2, zorder=3)
        ax.axvline(budget * 0.85, color=TEXT, linestyle="--", linewidth=1)
        ax.set_yticks(np.arange(len(mine)), [r["config"] for r in mine])
        ax.invert_yaxis()
        ax.set_xlabel(f"seconds ({budget:g} s budget; dashed: internal deadline 0.85 x budget)")
        style(ax)
    handles = [Patch(color=STAGE_COLORS[s], label=s) for s in STAGES]
    handles.append(Line2D([], [], color=TEXT, linewidth=2, label="returned"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.88), ncols=6, frameon=False, fontsize=9)
    save(fig, figures / "stages.png", top=0.82)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--instances", nargs="+", help="only suite names starting with these prefixes")
    args, _ = parser.parse_known_args(argv)
    _, tables, figures = folder(__file__)
    if not args.plot_only:
        measure(tables, args.instances)
    rows = read_csv(tables / "stages.csv")
    text = markdown(rows)
    (tables / "stages.md").write_text(text, encoding="utf-8")
    print(text)
    plot(rows, figures)


if __name__ == "__main__":
    main()
