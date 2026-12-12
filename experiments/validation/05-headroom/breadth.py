"""05 part breadth: several variants and seeds of the reviewed solver at the normal 20 s.

Each call is the reviewed combined solver at max_time = 20 s with one variant and one seed
(headroom_arms.VARIANTS). The best over all calls is what an ensemble of them would reach with
unlimited time; the spread over seeds shows how much the basin a run lands in matters.

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/validation/05-headroom/run.py --only breadth
    options: --instances B_1 C_1 D_1  --seeds 5  --variants reviewed trusted_warmup ...  --budget 20
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import headroom_arms as arms  # noqa: E402
from experiments.common import (  # noqa: E402
    BLUE, MAGENTA, ORANGE, AQUA, TEXT, folder, load, read_csv, save, style, titled_figure, write_csv,
)

import numpy as np  # noqa: E402

FIELDS = ("instance", "variant", "seed", "budget_s", "objective", "seconds", "lift")
COLORS = {"reviewed": BLUE, "trusted_warmup": ORANGE, "trust_start": AQUA, "huber_warmup": MAGENTA}
DEFAULT_INSTANCES = ("B_1", "C_1", "D_1")


def measure(tables, instances, variants, seeds, budget):
    path = tables / "breadth.csv"
    rows = [r for r in read_csv(path) if r["instance"] not in instances] if path.exists() else []
    for name in instances:
        param = load(name)
        best_x, best_f = None, np.inf
        for seed in range(seeds):                     # seed-major: the first calls cover every variant
            for variant in variants:
                x, value, seconds, lift = arms.run_variant(param, variant, seed, budget)
                rows.append({"instance": name, "variant": variant, "seed": seed, "budget_s": budget,
                             "objective": value, "seconds": round(seconds, 3), "lift": lift})
                print(f"{name} {variant:15s} seed {seed}  {value:.6e}  {seconds:5.1f}s  {lift}", flush=True)
                if value < best_f:
                    best_x, best_f = x, value
        np.save(tables / f"breadth-best-{name}.npy", best_x)   # start of the breadth+depth arm
        write_csv(path, rows, FIELDS)                           # saved per instance: a stop keeps the rest


def reviewed_median(rows, name):
    """The reference: median objective of the reviewed solver over its seeds (seed 0 alone can be lucky)."""
    return float(np.median([float(r["objective"]) for r in rows
                            if r["instance"] == name and r["variant"] == "reviewed"]))


def summarize(tables, rows, instances, variants):
    """Per instance and variant: median, best and worst gain over seeds, and median seconds."""
    out = []
    for name in instances:
        reference = reviewed_median(rows, name)
        for variant in variants:
            mine = [r for r in rows if r["instance"] == name and r["variant"] == variant]
            gains = [100 * (reference - float(r["objective"])) / reference for r in mine]
            out.append({"instance": name, "variant": variant, "seeds": len(mine),
                        "median_gain_pct": round(float(np.median(gains)), 3),
                        "best_gain_pct": round(max(gains), 3), "worst_gain_pct": round(min(gains), 3),
                        "median_seconds": round(float(np.median([float(r["seconds"]) for r in mine])), 2)})
    write_csv(tables / "breadth-summary.csv", out, ("instance", "variant", "seeds", "median_gain_pct",
                                                   "best_gain_pct", "worst_gain_pct", "median_seconds"))


def plot(tables, figures):
    rows = read_csv(tables / "breadth.csv")
    instances = sorted(dict.fromkeys(r["instance"] for r in rows))      # B_1 B_2 B_3 C_1 ...: one row per family
    variants = list(dict.fromkeys(r["variant"] for r in rows))
    summarize(tables, rows, instances, variants)
    ncols = min(3, len(instances))
    nrows = -(-len(instances) // ncols)
    fig, axes = titled_figure(
        "05  Headroom: how much do the start and warm-up variants change the 20 s result?",
        "Process: reviewed combined solver at 20 s, one dot per variant and seed (in-process, one thread). "
        "Gain = % lower objective than the median of the reviewed solver's seeds. Above 0 is better.",
        ncols=ncols, nrows=nrows, size=(max(10.0, 4.6 * ncols), 3.6 * nrows + 1.0))
    for ax in axes.flat[len(instances):]:
        ax.set_visible(False)
    for ax, name in zip(axes.flat, instances):
        mine = [r for r in rows if r["instance"] == name]
        reference = reviewed_median(rows, name)
        for k, variant in enumerate(variants):
            gains = [100 * (reference - float(r["objective"])) / reference for r in mine if r["variant"] == variant]
            ax.scatter(np.full(len(gains), k) + np.linspace(-0.15, 0.15, len(gains)), gains,
                       color=COLORS.get(variant, TEXT), s=28, zorder=3)
        ax.axhline(0, color=TEXT, linewidth=1)
        ax.set_xticks(range(len(variants)), [v.replace("_", "\n") for v in variants], fontsize=8.5)
        ax.set_title(name, loc="left", fontsize=10, color=TEXT)
        ax.set_ylabel("gain vs reviewed median (%)")
        style(ax)
    save(fig, figures / "breadth.png", top=1 - 1.0 / (3.6 * nrows + 1.0))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--instances", nargs="+", default=list(DEFAULT_INSTANCES))
    parser.add_argument("--variants", nargs="+", choices=arms.VARIANTS, default=list(arms.VARIANTS))
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--budget", type=float, default=20.0)
    parser.add_argument("--plot-only", action="store_true")
    args, _ = parser.parse_known_args(argv)
    _, tables, figures = folder(__file__)
    if not args.plot_only:
        measure(tables, args.instances, args.variants, args.seeds, args.budget)
    plot(tables, figures)


if __name__ == "__main__":
    main()
