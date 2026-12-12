"""07 Accuracy (M2): when the reviewed solver misplaces nodes on B, C and D, is it the solver or the data?

start_probe.py (fresh process, one thread, 5 s) on B, C and D at public size and at 5,000 nodes, 3 seeds:
  reviewed     the solver as graded
  truth_full   the same recipe started from x_true + 0.1 R noise
  truth_local  only the final polish, from x_true: the local minimum next to the truth
Comparing the reviewed objective with truth_local's says who is wrong. Above it: a better, correct layout
exists and the solver missed it (solver failure, worth fixing for the grade). Below it: the data prefer
the wrong layout (no objective-driven method can fix it).

For the reviewed solution, each misplaced node (error > R) is classed by its 2-hop neighborhood, aligned
rigidly to the truth (rotation or reflection, plus translation):
  shifted    the neighborhood is right (residual < 0.5 R) but sits in the wrong place
  flipped    the neighborhood is right only as a mirror image: a fold
  distorted  no rigid alignment fits (residual >= 0.5 R)
and the per-node error is compared with hops to the nearest anchor, degree, and the share of wrong edges.

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/validation/07-synthetic-data/run.py --only accuracy   # about 5 minutes
    python -B experiments/validation/07-synthetic-data/run.py --only accuracy --plot-only
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/validation/07-synthetic-data/run.py --only accuracy --noise additive
"""

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.common import (  # noqa: E402
    AQUA, BLUE, MAGENTA, ORANGE, TEXT, YELLOW, folder, read_csv, save, style, titled_figure,
    write_csv,
)

import numpy as np  # noqa: E402
from scipy.sparse import coo_matrix, identity  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

import problem  # noqa: E402
from graph.structure import anchor_hops  # noqa: E402
from experiments.pipelines.synthetic import mirror_across_anchor_line, position_error  # noqa: E402

_spec = importlib.util.spec_from_file_location("suite", Path(__file__).with_name("suite.py"))
suite = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(suite)

CONFIGS = ("B-1500", "B-5000", "C-2500", "C-5000", "D-1500", "D-5000")
VARIANTS = ("reviewed", "truth_full", "truth_local")
NOISE = {"kind": "multiplicative"}                        # set by --noise


def suffix():
    """'' for the suite's multiplicative noise, '-additive' for the sensitivity check."""
    return "" if NOISE["kind"] == "multiplicative" else f"-{NOISE['kind']}"


def instances_dir():
    return suite.INSTANCES.parent / f"instances{suffix()}"


def positions_dir():
    """Returned positions (gitignored, regenerated)."""
    return suite.INSTANCES.parent / f"positions{suffix()}"


def instance_path(name):
    """The suite instance, or its twin with the same geometry and wrong edges under another noise kind
    (same seed: only the noise scale differs). Twins are generated on first use."""
    path = instances_dir() / f"{name}.npz"
    if not path.exists():
        from experiments.pipelines.synthetic import generate
        config, family, n, seed = suite.config_of(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        generate(family, n, seed, noise_kind=NOISE["kind"]).save(path)
    return path
LOCAL_OK = 0.5                                            # 2-hop residual below this (in R): locally right
CLASSES = ("shifted", "flipped", "distorted")
CLASS_COLORS = dict(zip(CLASSES, (AQUA, MAGENTA, ORANGE)))
HOP_BINS = ((1, 5), (6, 10), (11, 20), (21, 10**6))

RUN_FIELDS = ("name", "config", "variant", "seconds", "objective", "objective_at_truth", "rmse_over_R",
              "nodes_off_by_R", "mirrored")
NODE_FIELDS = ("name", "config", "misplaced", "shifted", "flipped", "distorted", "rho_hops", "rho_degree",
               "rho_wrong_share", "max_hops") + tuple(f"off_hops_{a}_{b}" for a, b in HOP_BINS)


def run_variant(name, variant):
    positions_dir().mkdir(parents=True, exist_ok=True)
    out = positions_dir() / f"{name}-{variant}.npy"
    command = [sys.executable, "-B", str(Path(__file__).with_name("start_probe.py")),
               str(instance_path(name)), variant, str(out)]
    done = subprocess.run(command, capture_output=True, text=True, cwd=suite.ROOT)
    if done.returncode != 0:
        raise RuntimeError(f"start_probe failed on {name} {variant}:\n{done.stderr[-2000:]}")
    return json.loads(done.stdout.strip().splitlines()[-1])["seconds"], np.load(out)


def oriented(param, x, radius):
    """x, mirrored across the anchor line when that matches the truth better (collinear anchors, B)."""
    rmse, off, mirrored = position_error(param, x, radius)
    return (mirror_across_anchor_line(x, param.anchor_pos) if mirrored else x), rmse, off, mirrored


def two_hop_lists(n, edges):
    a = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n))
    a = (a + a.T + identity(n)).tocsr()
    reach = (a @ a).tocsr()
    return [reach.indices[reach.indptr[i]:reach.indptr[i + 1]] for i in range(n)]


def rigid_residual(est, true):
    """(RMS residual of the best proper rigid fit, of the best reflected fit) of est onto true."""
    e, t = est - est.mean(axis=0), true - true.mean(axis=0)
    u, _, vt = np.linalg.svd(e.T @ t)
    det = np.sign(np.linalg.det(u @ vt))
    fits = []
    for sign in (det, -det):                        # det(u diag(1, sign) vt) = +1, then -1
        rotation = u @ np.diag([1.0, sign]) @ vt
        fits.append(float(np.sqrt(np.mean(np.sum((e @ rotation - t) ** 2, axis=1)))))
    return tuple(fits)


def node_analysis(name, param, x, radius, wrong):
    """Per-node classes and error predictors for one reviewed solution (x already oriented)."""
    n = param.n
    error = np.linalg.norm(x - param.x_true, axis=1) / radius
    neighborhoods = two_hop_lists(n, param.edges)
    misplaced = np.flatnonzero((error > 1) & np.isin(np.arange(n), param.free))
    counts = dict.fromkeys(CLASSES, 0)
    for i in misplaced:
        proper, reflected = rigid_residual(x[neighborhoods[i]], param.x_true[neighborhoods[i]])
        best = min(proper, reflected) / radius
        counts["distorted" if best >= LOCAL_OK else ("shifted" if proper <= reflected else "flipped")] += 1
    hops = anchor_hops(n, param.edges, param.anchor)
    degree = np.bincount(param.edges.ravel(), minlength=n)
    wrong_count = np.bincount(param.edges[wrong].ravel(), minlength=n)
    free = param.free
    row = {"name": name, "config": suite.config_of(name)[0], "misplaced": len(misplaced),
           **{k: v / max(len(misplaced), 1) for k, v in counts.items()},
           "rho_hops": spearmanr(error[free], hops[free])[0],
           "rho_degree": spearmanr(error[free], degree[free])[0],
           "rho_wrong_share": spearmanr(error[free], wrong_count[free] / degree[free])[0],
           "max_hops": int(hops.max())}
    for a, b in HOP_BINS:
        inside = (hops[free] >= a) & (hops[free] <= b)
        row[f"off_hops_{a}_{b}"] = float(np.mean(error[free][inside] > 1)) if inside.any() else ""
    return row


def measure(tables, prefixes):
    runs, nodes = [], []
    names = [n for n in suite.suite_names(prefixes or CONFIGS) if suite.config_of(n)[0] in CONFIGS]
    for name in names:
        path = instance_path(name)
        param = problem.load(path)
        radius = param.meta["synthetic"]["radius"]
        wrong = np.load(path, allow_pickle=True)["wrong"]
        for variant in VARIANTS:
            seconds, x = run_variant(name, variant)
            x, rmse, off, mirrored = oriented(param, x, radius)
            runs.append({"name": name, "config": suite.config_of(name)[0], "variant": variant,
                         "seconds": seconds, "objective": param.objective(x),
                         "objective_at_truth": param.objective(param.x_true), "rmse_over_R": rmse,
                         "nodes_off_by_R": off, "mirrored": int(mirrored)})
            write_csv(tables / f"accuracy{suffix()}.csv", runs, RUN_FIELDS)
            print(f"  {name:<12} {variant:<12} {seconds:5.2f} s  {param.objective(x):.4e}  "
                  f"rmse {rmse:.2f} R  off {off:.2f}", flush=True)
            if variant == "reviewed":
                nodes.append(node_analysis(name, param, x, radius, wrong))
                write_csv(tables / f"accuracy{suffix()}-nodes.csv", nodes, NODE_FIELDS)


def by_name(runs):
    table = {}
    for r in runs:
        table.setdefault(r["name"], {})[r["variant"]] = r
    return table


def gap(a, b):
    """% by which objective a is above objective b."""
    return 100.0 * (float(a) / float(b) - 1.0)


def summarize(runs, nodes):
    table = by_name(runs)
    rows = []
    for config in CONFIGS:
        names = sorted(n for n in table if suite.config_of(n)[0] == config and len(table[n]) == len(VARIANTS))
        if not names:
            continue
        mine = [r for r in nodes if r["config"] == config]
        gaps = [gap(table[n]["reviewed"]["objective"], table[n]["truth_local"]["objective"]) for n in names]
        full_gaps = [gap(table[n]["truth_full"]["objective"], table[n]["truth_local"]["objective"]) for n in names]
        row = {"config": config, "seeds": len(names),
               "gap_reviewed_pct": float(np.median(gaps)), "gap_min": min(gaps), "gap_max": max(gaps),
               "solver_failures": sum(g > 0.5 for g in gaps),
               "gap_truth_full_pct": float(np.median(full_gaps))}
        for variant in VARIANTS:
            row[f"rmse_{variant}"] = float(np.median([float(table[n][variant]["rmse_over_R"]) for n in names]))
            row[f"off_{variant}"] = float(np.median([float(table[n][variant]["nodes_off_by_R"]) for n in names]))
        for key in CLASSES + ("rho_hops", "rho_degree", "rho_wrong_share"):
            row[key] = float(np.median([float(r[key]) for r in mine]))
        rows.append(row)
    return rows


def markdown(summary):
    lines = [
        "| config | reviewed above truth-local, median (range) | seeds > 0.5% | truth start above truth-local "
        "| off by > R: reviewed | truth start | truth-local | misplaced nodes: shifted / flipped / distorted "
        "| error vs hops (Spearman) |",
        "|---|---|---:|---:|---:|---:|---:|---|---:|"]
    for r in summary:
        lines.append(
            f"| {r['config']} | {r['gap_reviewed_pct']:+.2f}% ({r['gap_min']:+.2f} to {r['gap_max']:+.2f}) | "
            f"{r['solver_failures']}/{r['seeds']} | {r['gap_truth_full_pct']:+.2f}% | {r['off_reviewed']:.2f} | "
            f"{r['off_truth_full']:.2f} | {r['off_truth_local']:.2f} | {r['shifted']:.0%} / {r['flipped']:.0%} / "
            f"{r['distorted']:.0%} | {r['rho_hops']:+.2f} |")
    lines.append("")
    lines.append("Objective gaps: % above the local minimum next to the truth (truth-local), same instance. "
                 "Positive: a better, correct layout exists. Shares and correlations: medians over seeds.")
    return "\n".join(lines) + "\n"


def error_map(ax, name, title):
    path = instance_path(name)
    param = problem.load(path)
    radius = param.meta["synthetic"]["radius"]
    x, *_ = oriented(param, np.load(positions_dir() / f"{name}-reviewed.npy"), radius)
    error = np.linalg.norm(x - param.x_true, axis=1) / radius
    neighborhoods = two_hop_lists(param.n, param.edges)
    colors = np.full(param.n, "#c9ced6", dtype=object)
    for i in np.flatnonzero(error > 1):
        proper, reflected = rigid_residual(x[neighborhoods[i]], param.x_true[neighborhoods[i]])
        best = min(proper, reflected) / radius
        colors[i] = CLASS_COLORS["distorted" if best >= LOCAL_OK else ("shifted" if proper <= reflected else "flipped")]
    ax.scatter(*param.x_true.T, s=2, c=list(colors), edgecolors="none")
    ax.scatter(*param.anchor_pos.T, marker="D", s=24, color=TEXT, zorder=3)
    ax.set_title(title, fontsize=9.5, color=TEXT, loc="left")
    ax.set_aspect("equal")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    style(ax)
    ax.grid(False)


def plot(summary, figures):
    from matplotlib.patches import Patch
    fig, axes = titled_figure(
        "07  Accuracy: is it the solver or the data when nodes are misplaced?",
        "Process: start_probe.py, fresh process, one thread, 5 s, 3 seeds. Top left: % the reviewed objective "
        "(dots: seeds' median) lies above the local minimum next to the truth. Top right: what kind of error the "
        "misplaced nodes show. Bottom: seed 0 at 5,000 nodes, nodes at their true positions, colored by class.",
        ncols=3, nrows=2, size=(16, 10.5))
    configs = [r["config"] for r in summary]
    y = np.arange(len(configs))
    ax = axes[0][0]
    ax.barh(y, [r["gap_reviewed_pct"] for r in summary], color=BLUE, height=0.6, label="reviewed")
    ax.errorbar([r["gap_reviewed_pct"] for r in summary], y,
                xerr=[[r["gap_reviewed_pct"] - r["gap_min"] for r in summary],
                      [r["gap_max"] - r["gap_reviewed_pct"] for r in summary]], fmt="none", ecolor=TEXT)
    ax.scatter([r["gap_truth_full_pct"] for r in summary], y, color=YELLOW, zorder=3, label="truth start")
    ax.axvline(0, color=TEXT, linewidth=1)
    ax.set_yticks(y, configs)
    ax.invert_yaxis()
    ax.set_xlabel("% above truth-local objective (positive: solver missed a better layout)")
    ax.legend(frameon=False, fontsize=8.5)
    style(ax)
    ax = axes[0][1]
    left = np.zeros(len(summary))
    for c in CLASSES:
        values = np.array([r[c] for r in summary])
        ax.barh(y, values, left=left, color=CLASS_COLORS[c], height=0.6, label=c)
        left += values
    ax.set_yticks(y, [f"{r['config']}  ({r['off_reviewed']:.0%} off)" for r in summary])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of misplaced nodes (error > R)")
    ax.legend(frameon=False, fontsize=8.5, ncols=3, loc="upper left", bbox_to_anchor=(0, -0.1))
    style(ax)
    ax = axes[0][2]
    ax.barh(y - 0.2, [r["off_reviewed"] for r in summary], height=0.4, color=BLUE, label="reviewed")
    ax.barh(y + 0.2, [r["off_truth_local"] for r in summary], height=0.4, color=AQUA, label="truth-local")
    ax.set_yticks(y, configs)
    ax.invert_yaxis()
    ax.set_xlabel("share of nodes off by > R (median over seeds)")
    ax.legend(frameon=False, fontsize=8.5)
    style(ax)
    for ax, config in zip(axes[1], ("B-5000", "C-5000", "D-5000")):
        if (positions_dir() / f"{config}-s0-reviewed.npy").exists():
            error_map(ax, f"{config}-s0", f"{config}-s0, reviewed solution")
        else:
            ax.set_axis_off()
    handles = [Patch(color="#c9ced6", label="within R")] + [Patch(color=CLASS_COLORS[c], label=c) for c in CLASSES]
    axes[1][0].legend(handles=handles, frameon=False, fontsize=8.5, ncols=4, loc="upper left",
                      bbox_to_anchor=(0, -0.05))
    save(fig, figures / f"accuracy{suffix()}.png", top=0.88)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--instances", nargs="+", help="only suite names starting with these prefixes")
    parser.add_argument("--noise", choices=("multiplicative", "additive"), default="multiplicative",
                        help="noise model of the instances (additive: the M2 sensitivity check)")
    args, _ = parser.parse_known_args(argv)
    NOISE["kind"] = args.noise
    _, tables, figures = folder(__file__)
    if not args.plot_only:
        measure(tables, args.instances)
    summary = summarize(read_csv(tables / f"accuracy{suffix()}.csv"), read_csv(tables / f"accuracy{suffix()}-nodes.csv"))
    write_csv(tables / f"accuracy{suffix()}-summary.csv", summary, list(summary[0]))
    text = markdown(summary)
    (tables / f"accuracy{suffix()}.md").write_text(text, encoding="utf-8")
    print(text)
    plot(summary, figures)


if __name__ == "__main__":
    main()
