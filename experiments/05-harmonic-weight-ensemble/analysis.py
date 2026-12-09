"""Part analysis: tables and figures from tables/sweep.csv and tables/lifting.csv.

Every gain is relative to the reviewed start (sigma = 0) on the same instance, in percent of its
objective; positive means a lower (better) official objective.

  summary.md        repeat check, per-arm spread of the final upstream score, layout diversity,
                    best-of-K ensemble gains, selection by early stages, and the lifting check
  best_of_k.csv     expected gain of an ensemble of K starts (the reviewed start + K-1 noisy ones)
  selection.csv     the same ensembles, but picking the start by an earlier stage's score
  diversity.csv     how far the starts and the final layouts move, in median edge lengths
  figures/finals.png, figures/best_of_k.png
"""

import csv
from itertools import combinations
from math import comb

import numpy as np
from scipy.stats import spearmanr

from settings import FIGURES, INSTANCES, POSITIONS, TABLES, load


TIE = 0.01                               # course tie tolerance, percent
K_VALUES = (2, 4, 8, 16, 33)
STAGES = ("init", "warmup", "gnc", "polish_lm", "final")
DRAWS = 4000                             # Monte Carlo subsets for selection by an early stage
ARM_COLORS = {"σ=0.25": "#257de0", "σ=0.5": "#f47230", "σ=1": "#00b894", "jitter": "#f2a600"}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


def read(name):
    path = TABLES / name
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as source:
        return list(csv.DictReader(source))


def arm_name(row):
    return "jitter" if row["arm"] == "jitter" else f"σ={float(row['sigma']):g}"


def gain(reference, value):
    return 100.0 * (reference - value) / reference


def expected_min(values, draws, cap):
    """E[min(cap, min of `draws` values drawn without replacement)], exactly, via order statistics."""
    if draws == 0:
        return cap
    ordered = np.sort(values)
    n = len(ordered)
    probabilities = np.array([comb(n - i, draws - 1) for i in range(1, n + 1)], dtype=float) / comb(n, draws)
    return float(np.sum(probabilities * np.minimum(ordered, cap)))


def split(rows):
    """{instance: (reference row, {arm: [rows]})} from the sweep."""
    out = {}
    for row in rows:
        reference, arms = out.setdefault(row["instance"], [None, {}])
        if row["arm"] == "sigma" and float(row["sigma"]) == 0:
            out[row["instance"]][0] = reference or row
        else:
            arms.setdefault(arm_name(row), []).append(row)
    return out


def repeat_check(rows):
    lines = ["| Instance | Reviewed start, final upstream | Repeats | Max difference |", "|---|---:|---:|---:|"]
    for instance in INSTANCES:
        finals = [float(r["final_objective"]) for r in rows
                  if r["instance"] == instance and r["arm"] == "sigma" and float(r["sigma"]) == 0]
        if finals:
            spread = 100 * (max(finals) - min(finals)) / min(finals)
            lines.append(f"| {instance} | {finals[0]:.9e} | {len(finals)} | {spread:.2g}% |")
    return lines


def arm_table(groups):
    lines = ["| Instance | Arm | Median gain | Best gain | Worst gain | Better than reviewed (>0.01%) | Worse (>0.01%) |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for instance in INSTANCES:
        if instance not in groups:
            continue
        reference, arms = groups[instance]
        ref = float(reference["final_objective"])
        for arm, rows in arms.items():
            g = np.array([gain(ref, float(r["final_objective"])) for r in rows])
            lines.append(f"| {instance} | {arm} | {np.median(g):+.3f}% | {g.max():+.3f}% | {g.min():+.3f}% | "
                         f"{np.sum(g > TIE)}/{len(g)} | {np.sum(g < -TIE)}/{len(g)} |")
    return lines


def best_of_k(groups):
    rows = []
    for instance in INSTANCES:
        if instance not in groups:
            continue
        reference, arms = groups[instance]
        ref = float(reference["final_objective"])
        for arm, members in arms.items():
            finals = np.array([float(r["final_objective"]) for r in members])
            for k in range(1, len(finals) + 2):
                rows.append(dict(instance=instance, arm=arm, k=k,
                                 gain_pct=gain(ref, expected_min(finals, k - 1, ref))))
    return rows


def selection(groups, rng):
    """Ensembles of K (reviewed + K-1 noisy, sigma arms pooled), choosing by each stage's score."""
    rows = []
    for instance in INSTANCES:
        if instance not in groups:
            continue
        reference, arms = groups[instance]
        pool = [r for arm, members in arms.items() if arm != "jitter" for r in members]
        scores = {s: np.array([float(r[f"{s}_objective"]) for r in pool]) for s in STAGES}
        ref = {s: float(reference[f"{s}_objective"]) for s in STAGES}
        for k in K_VALUES[:-1]:
            picks = np.array([rng.choice(len(pool), k - 1, replace=False) for _ in range(DRAWS)])
            for stage in STAGES:
                stage_scores = np.column_stack([np.full(DRAWS, ref[stage]), scores[stage][picks]])
                finals = np.column_stack([np.full(DRAWS, ref["final"]), scores["final"][picks]])
                chosen = finals[np.arange(DRAWS), np.argmin(stage_scores, axis=1)]
                rows.append(dict(instance=instance, k=k, select_by=stage,
                                 gain_pct=float(np.mean(gain(ref["final"], chosen)))))
        for stage in STAGES[:-1]:
            rho = spearmanr(scores[stage], scores["final"]).statistic
            rows.append(dict(instance=instance, k="", select_by=f"spearman {stage}", gain_pct=float(rho)))
    return rows


def diversity(groups):
    rows = []
    for instance in INSTANCES:
        path = POSITIONS / f"{instance}.npz"
        if instance not in groups or not path.exists():
            continue
        param = load(instance)
        unit = float(np.median(param.dist))
        layouts = np.load(path)
        reference = layouts["sigma_0_0_0"][param.free]

        def rms(a, b):
            return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1)))) / unit

        for arm, members in groups[instance][1].items():
            finals = [layouts[f"{r['arm']}_{float(r['sigma']):g}_{r['seed']}_{r['repeat']}"][param.free]
                      for r in members]
            rows.append(dict(
                instance=instance, arm=arm,
                rubber_band_move=np.median([float(r["harmonic_rms"]) for r in members]) / unit,
                start_move=np.median([float(r["start_rms_vs_ref"]) for r in members]) / unit,
                final_move=np.median([rms(f, reference) for f in finals]),
                final_pairwise=np.median([rms(a, b) for a, b in combinations(finals, 2)]),
            ))
    return rows


def lifting_table(rows):
    lines = ["| Instance | Start | Converged upstream gain | 20 s final gain (each run) | Lift 1 starts at |",
             "|---|---|---:|---|---:|"]
    by_key = {}
    for row in rows:
        by_key.setdefault((row["instance"], row["arm"], row["sigma"], row["seed"]), []).append(row)
    for instance in INSTANCES:
        keys = [k for k in by_key if k[0] == instance]
        reference = [k for k in keys if k[1] == "sigma" and float(k[2]) == 0]
        if not reference:
            continue
        ref_runs = by_key[reference[0]]
        ref_final = np.mean([float(r["final_objective"]) for r in ref_runs])
        ref_up = float(ref_runs[0]["upstream_converged"])
        for key in reference + [k for k in keys if k not in reference]:
            runs = by_key[key]
            name = "reviewed (σ=0)" if key in reference else f"{arm_name(runs[0])}, seed {key[3]}"
            finals = ", ".join(f"{gain(ref_final, float(r['final_objective'])):+.3f}%" for r in runs)
            entry = np.mean([float(r["lift1_entry_s"]) for r in runs if r["lift1_entry_s"]])
            lines.append(f"| {instance} | {name} | {gain(ref_up, float(runs[0]['upstream_converged'])):+.3f}% | "
                         f"{finals} | {entry:.2f} s |")
    lines.append("")
    lines.append("20 s gains are relative to the mean of the reviewed start's timed runs on that instance.")
    return lines


def write_csv(name, rows):
    if rows:
        with (TABLES / name).open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def markdown(rows, columns, formats):
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for row in rows:
        lines.append("| " + " | ".join(format(row[c], formats.get(c, "")) for c in columns) + " |")
    return lines


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=8)


def plot_finals(groups):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    present = [i for i in INSTANCES if i in groups]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.5), sharey=False)
    rng = np.random.default_rng(0)
    for ax, instance in zip(axes.flat, present):
        reference, arms = groups[instance]
        ref = float(reference["final_objective"])
        for position, (arm, color) in enumerate(ARM_COLORS.items()):
            g = [gain(ref, float(r["final_objective"])) for r in arms.get(arm, [])]
            ax.scatter(position + rng.uniform(-0.18, 0.18, len(g)), g, s=18, color=color,
                       edgecolors="white", linewidths=0.6, zorder=3)
            if g:
                ax.hlines(np.median(g), position - 0.3, position + 0.3, color=TEXT, linewidth=1.5, zorder=4)
        ax.axhline(0, color=TEXT_2, linewidth=1, linestyle="--", zorder=2)
        ax.set_xticks(range(len(ARM_COLORS)), list(ARM_COLORS), color=TEXT)
        ax.set_title(instance, color=TEXT, fontsize=10, loc="left")
        style(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("Gain vs reviewed start (%)", color=TEXT_2, fontsize=9)
    fig.suptitle("Experiment 05 — final upstream objective of each random start", color=TEXT, fontsize=12,
                 x=0.01, ha="left")
    fig.text(0.01, 0.935, "Converged upstream (warm-up, GNC, LM, L-BFGS-B), no lifting. Dot = one start, "
             "bar = median, dashed line = reviewed start. Above 0 is better.", color=TEXT_2, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIGURES / "finals.png", dpi=150)
    plt.close(fig)


def plot_best_of_k(curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    present = [i for i in INSTANCES if any(r["instance"] == i for r in curves)]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.5))
    for ax, instance in zip(axes.flat, present):
        for arm, color in ARM_COLORS.items():
            points = [(r["k"], r["gain_pct"]) for r in curves if r["instance"] == instance and r["arm"] == arm]
            if not points:
                continue
            k, g = zip(*points)
            ax.plot(k, g, color=color, linewidth=2, label=arm)
            ax.annotate(arm, (k[-1], g[-1]), xytext=(4, 0), textcoords="offset points", color=TEXT_2,
                        fontsize=7, va="center")
        ax.axhline(0, color=TEXT_2, linewidth=1, linestyle="--")
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16, 32], ["1", "2", "4", "8", "16", "32"])
        ax.set_xlim(1, 50)
        ax.set_title(instance, color=TEXT, fontsize=10, loc="left")
        style(ax)
    for ax in axes[1]:
        ax.set_xlabel("Ensemble size K (reviewed start + K−1 random starts)", color=TEXT_2, fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel("Expected gain of the best (%)", color=TEXT_2, fontsize=9)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=4, frameon=False, fontsize=9)
    fig.suptitle("Experiment 05 — best-of-K ensemble gain", color=TEXT, fontsize=12, x=0.01, ha="left")
    fig.text(0.01, 0.935, "Exact expectation over random subsets; the best start is picked by its converged "
             "upstream score (an oracle choice). No lifting.", color=TEXT_2, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIGURES / "best_of_k.png", dpi=150)
    plt.close(fig)


def report():
    FIGURES.mkdir(parents=True, exist_ok=True)
    sweep_rows = read("sweep.csv")
    groups = split(sweep_rows)
    curves = best_of_k(groups)
    chosen = selection(groups, np.random.default_rng(0))
    spread_rows = diversity(groups)
    write_csv("best_of_k.csv", curves)
    write_csv("selection.csv", chosen)
    write_csv("diversity.csv", spread_rows)

    headline = [r for r in curves if r["k"] in K_VALUES]
    pivot = {}
    for r in headline:
        pivot.setdefault((r["instance"], r["arm"]), {})[r["k"]] = r["gain_pct"]
    best_rows = [dict(instance=i, arm=a, **{f"K={k}": v.get(k, float("nan")) for k in K_VALUES})
                 for (i, a), v in pivot.items()]
    select_rows = {}
    for r in chosen:
        if r["k"] != "":
            select_rows.setdefault((r["instance"], r["k"]), {})[r["select_by"]] = r["gain_pct"]
    select_table = [dict(instance=i, K=k, **v) for (i, k), v in select_rows.items()]
    rho_rows = {}
    for r in chosen:
        if r["k"] == "":
            rho_rows.setdefault(r["instance"], {})[r["select_by"].split()[1]] = r["gain_pct"]
    rho_table = [dict(instance=i, **v) for i, v in rho_rows.items()]

    lines = ["# Experiment 05 results (generated by analysis.py)", "",
             "## Repeatability of the converged upstream", "", *repeat_check(sweep_rows), "",
             "## Final upstream score per arm (gain vs reviewed start)", "", *arm_table(groups), "",
             "## Best-of-K ensemble (reviewed start + K−1 random starts, oracle choice)", "",
             *markdown(best_rows, ["instance", "arm", *(f"K={k}" for k in K_VALUES)],
                       {f"K={k}": "+.3f" for k in K_VALUES}), "",
             "## Choosing the start by an earlier stage (σ arms pooled, mean gain %)", "",
             *markdown(select_table, ["instance", "K", *STAGES], {s: "+.3f" for s in STAGES}), "",
             "Spearman rank correlation of each stage's score with the final upstream score (σ arms pooled):", "",
             *markdown(rho_table, ["instance", *STAGES[:-1]], {s: ".2f" for s in STAGES[:-1]}), "",
             "## Layout movement (median RMS over free sensors, in median measured edge lengths)", "",
             *markdown(spread_rows, ["instance", "arm", "rubber_band_move", "start_move", "final_move",
                                     "final_pairwise"],
                       {c: ".3f" for c in ("rubber_band_move", "start_move", "final_move", "final_pairwise")}),
             ""]
    lifting_rows = read("lifting.csv")
    if lifting_rows:
        lines += ["## Lifting check: full 20 s solver, timed", "", *lifting_table(lifting_rows), ""]
    (TABLES / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    plot_finals(groups)
    plot_best_of_k(curves)
    print("\n".join(lines))
