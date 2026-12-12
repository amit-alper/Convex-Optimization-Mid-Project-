"""08 Start scan: does a start we already have close the B and C gaps that experiment 07 measured?

probe.py (fresh process, one thread, 5 s) runs the reviewed solver with each start of probe.STARTS on
the 18 accuracy instances of experiment 07 (B-1500, B-5000, C-2500, C-5000, D-1500, D-5000, 3 seeds),
under both noise models. The start order rotates with the instance. Each run is scored by its gap to the
local minimum next to the truth (truth_local, from experiment 07's accuracy tables):
    gap = % by which the run's objective is above truth_local's (07's target: B about 2.5-3%, C about 1%).

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/starts/08-start-ideas/run.py --only start_scan   # about 25 minutes
    python -B experiments/starts/08-start-ideas/run.py --only start_scan --plot-only
"""

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.common import (  # noqa: E402
    AQUA, BLUE, MAGENTA, ORANGE, RED, TEXT, YELLOW, folder, read_csv, save, style, titled_figure, write_csv,
)

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SYNTHETIC = ROOT / "results" / "validation" / "07-synthetic-data"
CONFIGS = ("B-1500", "B-5000", "C-2500", "C-5000", "D-1500", "D-5000")
SEEDS = (0, 1, 2)
NOISES = ("multiplicative", "additive")

_spec = importlib.util.spec_from_file_location("probe08", HERE / "probe.py")
probe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(probe)
STARTS = probe.STARTS
COLORS = dict(zip(STARTS, (BLUE, AQUA, ORANGE, MAGENTA, YELLOW, RED)))
FIELDS = ("name", "config", "noise", "start", "seconds", "start_seconds", "start_objective", "objective",
          "truth_local", "gap_pct", "rmse_over_R", "nodes_off_by_R")


def suffix(noise):
    return "" if noise == "multiplicative" else f"-{noise}"


def truth_local(noise):
    """{instance name: objective of the local minimum next to the truth} from experiment 07."""
    rows = read_csv(SYNTHETIC / "tables" / f"accuracy{suffix(noise)}.csv")
    return {r["name"]: float(r["objective"]) for r in rows if r["variant"] == "truth_local"}


def run_probe(path, start):
    command = [sys.executable, "-B", str(HERE / "probe.py"), str(path), start]
    done = subprocess.run(command, capture_output=True, text=True, cwd=ROOT)
    if done.returncode != 0:
        raise RuntimeError(f"probe failed on {path.name} with {start}:\n{done.stderr[-2000:]}")
    return json.loads(done.stdout.strip().splitlines()[-1])


def measure(tables, only_configs):
    rows = []
    for noise in NOISES:
        reference = truth_local(noise)
        for k, (config, seed) in enumerate((c, s) for c in only_configs for s in SEEDS):
            name = f"{config}-s{seed}"
            path = SYNTHETIC / f"instances{suffix(noise)}" / f"{name}.npz"
            if not path.exists():
                raise SystemExit(f"{path} missing: run experiment 07's generate and accuracy parts first")
            order = STARTS[k % len(STARTS):] + STARTS[:k % len(STARTS)]
            for start in order:
                result = run_probe(path, start)
                gap = 100.0 * (result["objective"] / reference[name] - 1.0)
                rows.append({"name": name, "config": config, "noise": noise, "truth_local": reference[name],
                             "gap_pct": gap, **{f: result.get(f, "") for f in FIELDS if f in result}})
                write_csv(tables / "start-scan.csv", rows, FIELDS)
                print(f"  {noise[:4]} {name:<11} {start:<12} {result['seconds']:5.2f} s  "
                      f"gap {gap:+6.2f}%  off {result['nodes_off_by_R']:.2f}", flush=True)


def summarize(rows, starts=STARTS):
    """Per config and start, over seeds and both noise models: median gap, and wins against reviewed."""
    gaps = {}
    for r in rows:
        gaps.setdefault((r["config"], r["start"]), {})[(r["noise"], r["name"])] = float(r["gap_pct"])
    summary = []
    for config in CONFIGS:
        reviewed = gaps.get((config, "reviewed"), {})
        for start in starts:
            mine = gaps.get((config, start), {})
            if not mine:
                continue
            paired = [mine[k] - reviewed[k] for k in mine if k in reviewed]
            summary.append({"config": config, "start": start, "runs": len(mine),
                            "gap_median": float(np.median(list(mine.values()))),
                            "gap_min": min(mine.values()), "gap_max": max(mine.values()),
                            "vs_reviewed_median": float(np.median(paired)) if paired else "",
                            "better_than_reviewed": sum(d < -0.1 for d in paired),
                            "worse_than_reviewed": sum(d > 0.1 for d in paired)})
    return summary


def markdown(summary):
    lines = ["| config | start | gap to truth-local, median (range) | change vs reviewed, median | better / worse (by > 0.1%) |",
             "|---|---|---|---:|---|"]
    for r in summary:
        change = "" if r["start"] == "reviewed" else f"{float(r['vs_reviewed_median']):+.2f}%"
        tally = "" if r["start"] == "reviewed" else f"{r['better_than_reviewed']} / {r['worse_than_reviewed']} of {r['runs']}"
        lines.append(f"| {r['config']} | {r['start']} | {float(r['gap_median']):+.2f}% "
                     f"({float(r['gap_min']):+.2f} to {float(r['gap_max']):+.2f}) | {change} | {tally} |")
    lines.append("")
    lines.append("Gap: % above the local minimum next to the truth (experiment 07), 3 seeds x 2 noise models. "
                 "Change: paired difference in gap points against the reviewed start on the same instance.")
    return "\n".join(lines) + "\n"


def plot(summary, figures):
    fig, axes = titled_figure(
        "08  Start scan: gap to the truth's local minimum with each start (reviewed solver after the start)",
        "Process: probe.py, fresh process, one thread, 5 s; 3 seeds x 2 noise models per configuration. "
        "Bars: median gap; lines: range. Lower is better; 0 = the local minimum next to the truth.",
        size=(14, 6.5))
    ax = axes[0][0]
    configs = [c for c in CONFIGS if any(r["config"] == c for r in summary)]
    width = 0.8 / len(STARTS)
    for k, start in enumerate(STARTS):
        mine = {r["config"]: r for r in summary if r["start"] == start}
        xs = np.arange(len(configs)) + (k - (len(STARTS) - 1) / 2) * width
        med = [float(mine[c]["gap_median"]) if c in mine else np.nan for c in configs]
        low = [float(mine[c]["gap_min"]) if c in mine else np.nan for c in configs]
        high = [float(mine[c]["gap_max"]) if c in mine else np.nan for c in configs]
        ax.bar(xs, med, width, color=COLORS[start], label=start, zorder=2)
        ax.vlines(xs, low, high, color=TEXT, linewidth=0.8, zorder=3)
    ax.axhline(0, color=TEXT, linewidth=1)
    ax.set_xticks(np.arange(len(configs)), configs)
    ax.set_ylabel("% above truth-local objective")
    ax.legend(frameon=False, fontsize=8.5, ncols=len(STARTS), loc="upper left", bbox_to_anchor=(0, -0.08))
    style(ax)
    save(fig, figures / "start-scan.png", top=0.86)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--configs", nargs="+", choices=CONFIGS, default=list(CONFIGS))
    args, _ = parser.parse_known_args(argv)
    _, tables, figures = folder(__file__)
    if not args.plot_only:
        measure(tables, args.configs)
    summary = summarize(read_csv(tables / "start-scan.csv"))
    write_csv(tables / "start-scan-summary.csv", summary, list(summary[0]))
    text = markdown(summary)
    (tables / "start-scan.md").write_text(text, encoding="utf-8")
    print(text)
    plot(summary, figures)


if __name__ == "__main__":
    main()
