"""Part analysis: tables and a figure from the incumbents and branches parts.

Gains are relative to the incumbent's official objective, in percent; positive = lower objective.

  summary.md        the control, per-variant branch outcomes, branch costs, and the comparison with
                    lifting at equal time
  best_of_k.csv     expected gain of the best of K independent branches from the incumbent
  figures/gain_vs_time.png
"""

import csv
from math import comb

import numpy as np

from settings import FIGURES, INSTANCES, TABLES, VARIANTS


TIE = 0.01
INTERNAL_DEADLINE_S = 17.0         # the 20 s route returns by 0.85 x max_time
K_TABLE = (1, 2, 4, 8, 16)
KIND_COLORS = {"weights": "#257de0", "modes": "#f47230", "jitter": "#00b894"}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


def read(name):
    with (TABLES / name).open(encoding="utf-8") as source:
        return list(csv.DictReader(source))


def label(kind, strength):
    return f"{kind} σ={strength:g}" if kind == "weights" else f"{kind} {strength:g}"


def expected_best(gains, k):
    """E[max(0, best of k gains drawn without replacement)]: the incumbent is always kept."""
    ordered = np.sort(gains)[::-1]
    n = len(ordered)
    probabilities = np.array([comb(n - i, k - 1) for i in range(1, n + 1)], dtype=float) / comb(n, k)
    return float(np.sum(probabilities * np.maximum(ordered, 0.0)))


def group(rows):
    out = {}
    for row in rows:
        out.setdefault((row["instance"], row["kind"], float(row["strength"])), []).append(row)
    return out


def markdown(rows, columns, formats):
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for row in rows:
        lines.append("| " + " | ".join(format(row[c], formats.get(c, "")) for c in columns) + " |")
    return lines


def report():
    FIGURES.mkdir(parents=True, exist_ok=True)
    incumbents = {r["instance"]: r for r in read("incumbents.csv")}
    lifting = {r["instance"]: r for r in read("lifting.csv")}
    calibration = group(read("calibration.csv"))
    branches = group(read("branches.csv"))
    instances = [i for i in INSTANCES if i in incumbents]

    cost = {key: float(np.median([float(r["wall_s"]) for r in rows])) for key, rows in calibration.items()}
    gains = {key: np.array([float(r["gain_pct"]) for r in rows]) for key, rows in branches.items()}

    control_rows = []
    for instance in instances:
        none = calibration[(instance, "none", 0.0)][0]
        lift = lifting[instance]
        control_rows.append(dict(instance=instance, upstream_s=float(incumbents[instance]["upstream_s"]),
                                 repolish_gain=float(none["gain_pct"]), repolish_s=float(none["wall_s"]),
                                 lift_gain=float(lift["gain_pct"]), lift_s=float(lift["lifting_s"]),
                                 lift_status=f"{lift['lift1_status']} / {lift['lift2_status']}"))

    variant_rows, curve_rows = [], []
    for instance in instances:
        for kind, strength in VARIANTS:
            key = (instance, kind, strength)
            if key not in gains:
                continue
            g = gains[key]
            variant_rows.append(dict(instance=instance, variant=label(kind, strength),
                                     improved=f"{np.sum(g > TIE)}/{len(g)}", median=float(np.median(g)),
                                     best=float(g.max()), worst=float(g.min()), cost_s=cost[key],
                                     **{f"K={k}": expected_best(g, k) for k in K_TABLE}))
            for k in range(1, len(g) + 1):
                curve_rows.append(dict(instance=instance, kind=kind, strength=strength, k=k,
                                       seconds=k * cost[key], gain_pct=expected_best(g, k)))
    write_csv("best_of_k.csv", curve_rows)

    # One strength per kind for the headline, chosen by the median best-of-4 gain over all instances.
    chosen = {}
    for kind in KIND_COLORS:
        options = [s for k, s in VARIANTS if k == kind]
        chosen[kind] = max(options, key=lambda s: np.median(
            [expected_best(gains[(i, kind, s)], 4) for i in instances if (i, kind, s) in gains]))

    equal_rows = []
    for row in control_rows:
        instance, budget = row["instance"], row["lift_s"]
        entry = dict(instance=instance, lift_s=budget, lifting=row["lift_gain"])
        for kind, strength in chosen.items():
            key = (instance, kind, strength)
            k = int(budget // cost[key])
            g = gains[key]
            entry[kind] = expected_best(g, min(max(k, 1), len(g))) if k >= 1 else 0.0
            entry[f"{kind}_K"] = f"{k}" + ("*" if k > len(g) else "")
        equal_rows.append(entry)

    # Time the 20 s solver leaves unused after lifting (internal deadline 0.85 x 20 s = 17 s).
    slack_rows = []
    for row in control_rows:
        instance = row["instance"]
        slack = max(0.0, INTERNAL_DEADLINE_S - row["upstream_s"] - row["lift_s"])
        key = (instance, "weights", chosen["weights"])
        k = int(slack // cost[key])
        slack_rows.append(dict(instance=instance, upstream_s=row["upstream_s"], lift_s=row["lift_s"], slack_s=slack,
                               branches=k, estimate=expected_best(gains[key], min(k, len(gains[key]))) if k else 0.0))

    lines = [
        "# Experiment 06 results (generated by analysis.py)", "",
        "## Incumbent, control and lifting baseline", "",
        "Repolish = LM + L-BFGS-B on the incumbent with no perturbation. Lifting = the reviewed 20 s policy "
        "from the same incumbent with the time the solver has left. Times are solo wall-clock seconds.", "",
        *markdown(control_rows, ["instance", "upstream_s", "repolish_gain", "repolish_s", "lift_gain", "lift_s",
                                 "lift_status"],
                  {"upstream_s": ".2f", "repolish_gain": "+.3f", "repolish_s": ".2f", "lift_gain": "+.3f",
                   "lift_s": ".2f"}), "",
        "## Branches per variant (16 seeds each)", "",
        "improved = branches better than the incumbent by more than 0.01%; K=k = expected gain (%) of the "
        "best of k branches, keeping the incumbent; cost_s = solo seconds per branch.", "",
        *markdown(variant_rows, ["instance", "variant", "improved", "median", "best", "worst", "cost_s",
                                 *(f"K={k}" for k in K_TABLE)],
                  {"median": "+.3f", "best": "+.3f", "worst": "+.3f", "cost_s": ".2f",
                   **{f"K={k}": "+.3f" for k in K_TABLE}}), "",
        "## Equal time: branches instead of lifting", "",
        "Expected gain (%) of the best of the branches that fit in the lifting time (K = that many; "
        "* = more than the 16 measured, capped at 16). Strengths: "
        + ", ".join(label(k, s) for k, s in chosen.items()) + " (best median best-of-4 over all instances).", "",
        *markdown(equal_rows, ["instance", "lift_s", "lifting", *(c for kind in chosen for c in (kind, f"{kind}_K"))],
                  {"lift_s": ".2f", "lifting": "+.3f", **{kind: "+.3f" for kind in chosen}}), "",
        "## Unused time after lifting", "",
        f"slack_s = {INTERNAL_DEADLINE_S:g} s internal deadline − upstream − lifting (solo times). branches = "
        f"weights σ={chosen['weights']:g} branches that fit; estimate = their expected best-of-K gain measured "
        "from the pre-lift incumbent (not verified after lifting).", "",
        *markdown(slack_rows, ["instance", "upstream_s", "lift_s", "slack_s", "branches", "estimate"],
                  {"upstream_s": ".2f", "lift_s": ".2f", "slack_s": ".2f", "estimate": "+.3f"}), "",
    ]
    (TABLES / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    plot(instances, curve_rows, chosen, control_rows)
    print("\n".join(lines))


def write_csv(name, rows):
    with (TABLES / name).open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(instances, curves, chosen, controls):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 3, figsize=(11, 9.5))
    for ax, instance in zip(axes.flat, instances):
        control = next(c for c in controls if c["instance"] == instance)
        for kind, strength in chosen.items():
            points = [(r["seconds"], r["gain_pct"]) for r in curves
                      if r["instance"] == instance and r["kind"] == kind and r["strength"] == strength]
            seconds, gain = zip(*points)
            ax.plot(seconds, gain, color=KIND_COLORS[kind], linewidth=2, label=label(kind, strength))
        ax.scatter([control["lift_s"]], [control["lift_gain"]], s=70, marker="D", color=TEXT, zorder=5,
                   edgecolors="white", linewidths=1.5, label="lifting (20 s policy)")
        ax.scatter([control["repolish_s"]], [control["repolish_gain"]], s=60, marker="s", color=TEXT_2, zorder=5,
                   edgecolors="white", linewidths=1.5, label="repolish, no noise")
        ax.axhline(0, color=TEXT_2, linewidth=1, linestyle="--")
        ax.set_title(instance, color=TEXT, fontsize=10, loc="left")
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=TEXT_2, labelsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Solo seconds (K branches × cost per branch)", color=TEXT_2, fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel("Expected gain vs incumbent (%)", color=TEXT_2, fontsize=9)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig.suptitle("Experiment 06 — best of K perturb-and-repolish branches vs lifting, at equal time",
                 color=TEXT, fontsize=12, x=0.01, ha="left")
    fig.text(0.01, 0.955, "Same converged incumbent for every branch, always kept. Line = expected best of K "
             "branches; diamond = lifting from that incumbent.", color=TEXT_2, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(FIGURES / "gain_vs_time.png", dpi=150)
    plt.close(fig)
