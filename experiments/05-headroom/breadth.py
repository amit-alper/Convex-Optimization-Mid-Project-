"""05 part breadth: several variants and seeds of the reviewed solver at the normal 20 s.

Each call is the reviewed combined solver at max_time = 20 s with one variant and one seed
(headroom_arms.VARIANTS). The best over all calls is what an ensemble of them would reach with
unlimited time; the spread over seeds shows how much the basin a run lands in matters.

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/05-headroom/run.py --only breadth
    options: --instances B_1 C_1 D_1  --seeds 5  --variants reviewed trusted_warmup ...  --budget 20
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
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


def plot(tables, figures):
    rows = read_csv(tables / "breadth.csv")
    instances = list(dict.fromkeys(r["instance"] for r in rows))
    variants = list(dict.fromkeys(r["variant"] for r in rows))
    fig, axes = titled_figure(
        "05  Headroom: how much do the start and warm-up variants change the 20 s result?",
        "Process: reviewed combined solver at 20 s, one dot per variant and seed (in-process, one thread). "
        "Gain = % lower objective than the reviewed solver (reviewed, seed 0). Above 0 is better.",
        ncols=len(instances), size=(max(10.0, 4.6 * len(instances)), 4.6))
    for ax, name in zip(axes[0], instances):
        mine = [r for r in rows if r["instance"] == name]
        reference = next(float(r["objective"]) for r in mine if r["variant"] == "reviewed" and r["seed"] == "0")
        for k, variant in enumerate(variants):
            gains = [100 * (reference - float(r["objective"])) / reference for r in mine if r["variant"] == variant]
            ax.scatter(np.full(len(gains), k) + np.linspace(-0.15, 0.15, len(gains)), gains,
                       color=COLORS.get(variant, TEXT), s=28, zorder=3)
        ax.axhline(0, color=TEXT, linewidth=1)
        ax.set_xticks(range(len(variants)), [v.replace("_", "\n") for v in variants], fontsize=8.5)
        ax.set_title(name, loc="left", fontsize=10, color=TEXT)
        ax.set_ylabel("gain vs reviewed 20 s (%)")
        style(ax)
    save(fig, figures / "breadth.png", top=0.82)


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
