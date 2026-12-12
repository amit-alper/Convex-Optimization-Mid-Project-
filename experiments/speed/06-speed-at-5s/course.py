"""06 part course: the reviewed solver as graded (course runner), and the C_3 outlier probe.

1. The reviewed combined solver through the course runner (a fresh process, one CPU thread, exactly
   as graded) at 5 s and 20 s, `--repeats` times on each instance. This confirms "5 s ~ 20 s" the
   graded way.
2. The C_3 probe: the reviewed 5 s solver `--probes` times on C_3, each in a fresh process that also
   saves the stage log (every offered point with its time), so a bad run shows which stage went wrong.

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/speed/06-speed-at-5s/run.py --only course
    options: --instances B_1 ...  --repeats 5  --probes 20
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.common import (  # noqa: E402
    AQUA, BLUE, ORANGE, TEXT, folder, read_csv, run_in_course_runner, save, style, titled_figure, write_csv,
)

import numpy as np  # noqa: E402

SOLVER = "gnc_v5_lbfgsb_combined_lifting"
INSTANCES = ("B_1", "B_2", "B_3", "C_1", "C_2", "C_3", "D_1", "D_2", "D_3")
FIELDS = ("instance", "budget_s", "repeat", "objective", "status")
PROBE_FIELDS = ("probe", "objective", "seconds", "lift", "stages")
PROBE = Path(__file__).resolve().parent / "probe.py"
COLORS = {"B": BLUE, "C": ORANGE, "D": AQUA}


def measure_course(tables, instances, repeats):
    path = tables / "course.csv"
    rows = [r for r in read_csv(path) if r["instance"] not in instances] if path.exists() else []
    for name in instances:
        for repeat in range(repeats):
            for budget in ((5.0, 20.0) if repeat % 2 == 0 else (20.0, 5.0)):
                _x, value, status = run_in_course_runner(SOLVER, name, budget)
                rows.append({"instance": name, "budget_s": budget, "repeat": repeat,
                             "objective": "" if value is None else value, "status": status})
                print(f"{name} {budget:4g}s rep {repeat}  {value if value is None else f'{value:.6e}'}  {status}",
                      flush=True)
        write_csv(path, rows, FIELDS)


def measure_probe(tables, probes):
    rows, logs = [], {}
    for probe in range(probes):
        done = subprocess.run([sys.executable, "-B", str(PROBE), "C_3", "5"], capture_output=True, text=True)
        result = json.loads(done.stdout.strip().splitlines()[-1])
        logs[probe] = result["log"]
        stages = " > ".join(f"{tag}@{t:.2f}" for t, tag, _ in result["log"]
                            if tag in ("warmup", "gnc", "polish lm", "polish lbfgsb", "lift recovery"))
        rows.append({"probe": probe, "objective": result["objective"], "seconds": round(result["seconds"], 3),
                     "lift": result["lift"], "stages": stages})
        print(f"C_3 probe {probe}  {result['objective']:.6e}  {result['seconds']:.2f}s  {result['lift']}", flush=True)
    write_csv(tables / "c3-probe.csv", rows, PROBE_FIELDS)
    (tables / "c3-probe-logs.json").write_text(json.dumps(logs), encoding="utf-8")


def summarize(tables, rows):
    lines = ["| Instance | 5 s median | 20 s median | 20 s better by | 5 s spread | 20 s spread | not ok |",
             "|---|---|---|---|---|---|---|"]
    for name in dict.fromkeys(r["instance"] for r in rows):
        cells, spreads = {}, {}
        for budget in ("5.0", "20.0"):
            values = [float(r["objective"]) for r in rows
                      if r["instance"] == name and r["budget_s"] == budget and r["objective"]]
            cells[budget] = float(np.median(values))
            spreads[budget] = 100 * (max(values) - min(values)) / min(values)
        bad = sum(r["status"] != "ok" for r in rows if r["instance"] == name)
        gap = 100 * (cells["5.0"] - cells["20.0"]) / cells["5.0"]
        lines.append(f"| {name} | {cells['5.0']:.4e} | {cells['20.0']:.4e} | {gap:+.2f}% | "
                     f"{spreads['5.0']:.2f}% | {spreads['20.0']:.2f}% | {bad} |")
    (tables / "course.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def plot(tables, figures):
    rows = read_csv(tables / "course.csv")
    summarize(tables, rows)
    instances = list(dict.fromkeys(r["instance"] for r in rows))
    fig, axes = titled_figure(
        "06  As graded: the reviewed solver at 5 s and 20 s through the course runner",
        "Process: course runner (fresh process, one CPU thread), one dot per run. "
        "Value = objective relative to the instance's 20 s median; below 1 is better.", size=(10, 4.6))
    ax = axes[0][0]
    for k, name in enumerate(instances):
        mine = [r for r in rows if r["instance"] == name and r["objective"]]
        reference = float(np.median([float(r["objective"]) for r in mine if r["budget_s"] == "20.0"]))
        for offset, budget, marker in ((-0.15, "5.0", "o"), (0.15, "20.0", "s")):
            values = [float(r["objective"]) / reference for r in mine if r["budget_s"] == budget]
            ax.scatter(np.full(len(values), k + offset), values, color=COLORS.get(name[0], TEXT), marker=marker,
                       s=22, zorder=3, label=f"{budget[:-2]} s" if k == 0 else None)
    ax.axhline(1, color=TEXT, linewidth=1)
    ax.set_xticks(range(len(instances)), instances)
    ax.set_ylabel("objective / 20 s median")
    style(ax)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=TEXT, loc="upper right")
    save(fig, figures / "course.png", top=0.84)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--instances", nargs="+", default=list(INSTANCES))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--probes", type=int, default=20)
    parser.add_argument("--plot-only", action="store_true")
    args, _ = parser.parse_known_args(argv)
    _, tables, figures = folder(__file__)
    if not args.plot_only:
        measure_course(tables, args.instances, args.repeats)
        if args.probes:
            measure_probe(tables, args.probes)
    plot(tables, figures)


if __name__ == "__main__":
    main()
