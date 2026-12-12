"""07 Slow machine (M1): what would a 2x slower grader cost, or a 2x faster solver gain, at 5,000 nodes?

probe.py --factor N (experiment 06's emulation: the reviewed 5 s recipe with every time setting x N) at
N = 0.5 (a 2x slower machine), 1 (the reviewed solver) and 2 (a 2x faster solver), in a fresh process
with one thread. Configurations: every family at 5,000 nodes (B, C, D, H0, H1, H3, H5) and the
public sizes (B-1500, C-2500, D-1500) for comparison; 3 seeds; the factor order alternates by seed.
Gain = % lower objective than N = 1 on the same instance; above 0 is better.

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/validation/07-synthetic-data/run.py --only slow_machine   # about 12 minutes
    python -B experiments/validation/07-synthetic-data/run.py --only slow_machine --plot-only
"""

import argparse
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.common import (  # noqa: E402
    AQUA, BLUE, MAGENTA, ORANGE, TEXT, TEXT_2, YELLOW, folder, read_csv, save, style, titled_figure, write_csv,
)

import numpy as np  # noqa: E402

_spec = importlib.util.spec_from_file_location("suite", Path(__file__).with_name("suite.py"))
suite = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(suite)

FACTORS = (0.5, 1.0, 2.0)
CONFIGS = ("B-1500", "C-2500", "D-1500", "B-5000", "C-5000", "D-5000", "H0-5000", "H1-5000", "H3-5000", "H5-5000")
FIELDS = ("name", "config", "seed", "factor", "seconds", "objective", "lift", "gnc_reached_mu_1", "rmse_over_R",
          "nodes_off_by_R")
SUMMARY = ("config", "n", "gain_x0.5_median", "gain_x0.5_min", "gain_x0.5_max", "gain_x2_median", "gain_x2_min",
           "gain_x2_max", "rmse_x0.5", "rmse_x1", "rmse_x2")
COLORS = {"B": BLUE, "C": ORANGE, "D": AQUA, "H0": YELLOW, "H1": MAGENTA, "H3": TEXT_2, "H5": TEXT}


def measure(tables, configs):
    rows = []
    for config in configs:
        for seed in (0, 1, 2):
            name = f"{config}-s{seed}"
            for factor in (FACTORS if seed % 2 == 0 else FACTORS[::-1]):
                result = suite.run_probe(name, 5.0, factor)
                row = {k: result.get(k, "") for k in FIELDS}
                row.update(name=name, config=config, seed=seed, factor=factor)
                rows.append(row)
                write_csv(tables / "slow-machine.csv", rows, FIELDS)
                print(f"  {name:<12} x{factor:<4g} {result['seconds']:5.2f} s  {result['objective']:.4e}  "
                      f"lift {result['lift']}", flush=True)


def summarize(rows):
    out = []
    for config in dict.fromkeys(r["config"] for r in rows):
        mine = [r for r in rows if r["config"] == config]
        objective = {(r["seed"], float(r["factor"])): float(r["objective"]) for r in mine}
        seeds = sorted({r["seed"] for r in mine})
        row = {"config": config, "n": suite.config_of(f"{config}-s0")[2]}
        for factor, key in ((0.5, "x0.5"), (2.0, "x2")):
            gains = [100 * (objective[(s, 1.0)] - objective[(s, factor)]) / objective[(s, 1.0)] for s in seeds
                     if (s, factor) in objective and (s, 1.0) in objective]
            row.update({f"gain_{key}_median": float(np.median(gains)), f"gain_{key}_min": min(gains),
                        f"gain_{key}_max": max(gains)})
        for factor, key in ((0.5, "x0.5"), (1.0, "x1"), (2.0, "x2")):
            row[f"rmse_{key}"] = float(np.median([float(r["rmse_over_R"]) for r in mine if float(r["factor"]) == factor]))
        out.append(row)
    return out


def markdown(summary):
    lines = ["| config | 2x slower machine (x0.5) | 2x faster solver (x2) | RMS error / R at x0.5 | x1 | x2 |",
             "|---|---|---|---:|---:|---:|"]
    for s in summary:
        lines.append(f"| {s['config']} | {s['gain_x0.5_median']:+.2f}% ({s['gain_x0.5_min']:+.2f} to "
                     f"{s['gain_x0.5_max']:+.2f}) | {s['gain_x2_median']:+.2f}% ({s['gain_x2_min']:+.2f} to "
                     f"{s['gain_x2_max']:+.2f}) | {s['rmse_x0.5']:.2f} | {s['rmse_x1']:.2f} | {s['rmse_x2']:.2f} |")
    lines.append("")
    lines.append("Gain: % lower objective than the reviewed 5 s solver (x1) on the same instance, median over 3 seeds "
                 "(range). Negative = worse.")
    return "\n".join(lines) + "\n"


def plot(summary, figures):
    fig, axes = titled_figure(
        "07  Slow machine: the 5 s solver emulated 2x slower and 2x faster",
        "Process: probe.py --factor N in a fresh process, one thread (experiment 06's emulation), 3 seeds. "
        "Gain over the reviewed 5 s solver (N = 1); above 0 is better.",
        size=(10, 4.8))
    ax = axes[0][0]
    for s in summary:
        family = s["config"].split("-")[0]
        marker = "o" if s["n"] == 5000 else "s"
        ax.plot([0.5, 1.0, 2.0], [s["gain_x0.5_median"], 0.0, s["gain_x2_median"]], color=COLORS[family],
                marker=marker, markersize=5, linestyle="-" if s["n"] == 5000 else ":", label=s["config"])
    ax.axhline(0, color=TEXT, linewidth=1)
    ax.axhline(0.5, color=TEXT_2, linewidth=0.8, linestyle="--")
    ax.set_xscale("log", base=2)
    ax.set_xticks(FACTORS, ["x0.5 (2x slower)", "x1", "x2 (2x faster)"])
    ax.set_ylabel("gain over the reviewed 5 s solver, %")
    style(ax)
    ax.legend(frameon=False, fontsize=8, ncols=2, loc="upper left")
    save(fig, figures / "slow-machine.png", top=0.84)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS), help="configurations such as C-5000")
    args, _ = parser.parse_known_args(argv)
    _, tables, figures = folder(__file__)
    if not args.plot_only:
        measure(tables, args.configs)
    summary = summarize(read_csv(tables / "slow-machine.csv"))
    write_csv(tables / "slow-machine-summary.csv", summary, SUMMARY)
    text = markdown(summary)
    (tables / "slow-machine.md").write_text(text, encoding="utf-8")
    print(text)
    plot(summary, figures)


if __name__ == "__main__":
    main()
