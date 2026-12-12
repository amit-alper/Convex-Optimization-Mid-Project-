"""07 Fingerprint: which noise model makes synthetic twins that look like the public instances?

Truth-free statistics (the same ones a solver could compute) on every public instance, and on
synthetic twins of it (same family, n and mean degree; experiments.pipelines.synthetic.twin) under four noise
models: correct-edge noise additive (sigma R) or multiplicative (sigma l), and wrong distances
uniform on [0, 2R] or (control) [0, R]. Two seeds per model.

Statistics: mean, min, max degree; quantiles of d / max(d); share of distances beyond 0.55 max(d);
violated-triangle share and flagged-edge share (graph/triangles.py); most hops to an anchor;
anchor detour (core/features.py); Kolmogorov-Smirnov distance between the twin's and the public
d / max(d) distributions.

    python -B experiments/validation/07-synthetic-data/run.py --only fingerprint              # about a minute
    python -B experiments/validation/07-synthetic-data/run.py --only fingerprint --plot-only
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.common import (  # noqa: E402
    AQUA, BLUE, MAGENTA, ORANGE, YELLOW, folder, grouped_bars, load, read_csv, save, titled_figure, write_csv,
)

import numpy as np  # noqa: E402

from core.features import anchor_detour  # noqa: E402
from graph.structure import anchor_hops, degrees  # noqa: E402
from graph.triangles import triangle_scores  # noqa: E402
from experiments.pipelines.synthetic import to_instance, twin  # noqa: E402

INSTANCES = [f"{kind}_{i}" for kind in "ABCD" for i in (1, 2, 3)]
MODELS = [("additive", "uniform2R"), ("multiplicative", "uniform2R"),
          ("additive", "uniformR"), ("multiplicative", "uniformR")]
SEEDS = (0, 1)
SOURCES = ["public"] + [f"{noise}/{wrong}" for noise, wrong in MODELS]
COLORS = dict(zip(SOURCES, (BLUE, ORANGE, AQUA, YELLOW, MAGENTA)))
STATS = ("mean_degree", "min_degree", "max_degree", "d_q10", "d_q50", "d_q90", "tail_share",
         "violated_triangles", "flagged_edges", "max_anchor_hops", "anchor_detour", "ks_to_public")
FIELDS = ("instance", "family", "source", "seed") + STATS


def ks_distance(a, b):
    """Largest gap between the empirical distribution functions of samples a and b."""
    grid = np.sort(np.concatenate([a, b]))
    cdf_a = np.searchsorted(np.sort(a), grid, side="right") / len(a)
    cdf_b = np.searchsorted(np.sort(b), grid, side="right") / len(b)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def statistics(param, public_scaled):
    free = np.setdiff1d(np.arange(param.n), param.anchor)
    deg = degrees(param.n, param.edges)[free]
    scaled = param.dist / param.dist.max()
    tri = triangle_scores(param.n, param.edges, param.dist)
    hops = anchor_hops(param.n, param.edges, param.anchor)
    return {"mean_degree": 2 * len(param.edges) / param.n, "min_degree": int(deg.min()),
            "max_degree": int(deg.max()), "d_q10": np.quantile(scaled, 0.1), "d_q50": np.quantile(scaled, 0.5),
            "d_q90": np.quantile(scaled, 0.9), "tail_share": float(np.mean(scaled > 0.55)),
            "violated_triangles": float(tri.violated.mean()), "flagged_edges": float(tri.flagged().mean()),
            "max_anchor_hops": int(hops.max()), "anchor_detour": anchor_detour(param),
            "ks_to_public": ks_distance(scaled, public_scaled)}


def measure():
    rows = []
    for name in INSTANCES:
        public = load(name)
        public_scaled = public.dist / public.dist.max()
        rows.append({"instance": name, "family": name[0], "source": "public", "seed": "",
                     **statistics(public, public_scaled)})
        for noise, wrong in MODELS:
            for seed in SEEDS:
                param = to_instance(twin(public, seed, noise_kind=noise, wrong_kind=wrong))
                rows.append({"instance": name, "family": name[0], "source": f"{noise}/{wrong}", "seed": seed,
                             **statistics(param, public_scaled)})
        print(f"  {name} done", flush=True)
    return rows


def summary(rows):
    """Markdown table: mean of each statistic per family and source."""
    keys = ("mean_degree", "min_degree", "d_q50", "tail_share", "violated_triangles", "flagged_edges",
            "max_anchor_hops", "anchor_detour", "ks_to_public")
    lines = ["| family | source | " + " | ".join(keys) + " |", "|---|---|" + "---:|" * len(keys)]
    for family in "ABCD":
        for source in SOURCES:
            chosen = [r for r in rows if r["family"] == family and r["source"] == source]
            values = [np.mean([float(r[k]) for r in chosen]) for k in keys]
            lines.append(f"| {family} | {source} | " + " | ".join(f"{v:.3g}" for v in values) + " |")
    return "\n".join(lines) + "\n"


def family_means(rows, key):
    return {source: [np.mean([float(r[key]) for r in rows if r["family"] == f and r["source"] == source])
                     for f in "ABCD"] for source in SOURCES}


def plot(rows, figures):
    fig, axes = titled_figure(
        "07  Public instances against synthetic twins under four noise models",
        "Process: truth-free statistics of each public instance and of its twins (same family, n and mean "
        "degree; 2 seeds per model), averaged per family. No solver.",
        ncols=3, size=(15, 4.6))
    for ax, (key, label) in zip(axes[0], (("violated_triangles", "violated-triangle share"),
                                          ("tail_share", "share of d beyond 0.55 max(d)"),
                                          ("ks_to_public", "KS distance of d / max(d) to public"))):
        means = family_means(rows, key)
        grouped_bars(ax, list("ABCD"), [(s, COLORS[s], means[s]) for s in SOURCES], ylabel=label)
        ax.get_legend().remove()
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.87), ncols=5, frameon=False, fontsize=9)
    save(fig, figures / "fingerprint.png", top=0.8)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true")
    args, _ = parser.parse_known_args(argv)
    _, tables, figures = folder(__file__)
    if not args.plot_only:
        write_csv(tables / "fingerprint.csv", measure(), FIELDS)
    rows = read_csv(tables / "fingerprint.csv")
    text = summary(rows)
    (tables / "fingerprint-summary.md").write_text(text, encoding="utf-8")
    print(text)
    plot(rows, figures)


if __name__ == "__main__":
    main()
