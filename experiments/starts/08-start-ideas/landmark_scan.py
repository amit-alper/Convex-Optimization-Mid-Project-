"""08 Landmark scan: does trusted MDS with landmarks keep trusted_mds's B-1500 gain at 5,000 nodes?

The start scan (start_scan.py) found trusted_mds best on B-1500, but above about 2,000 nodes its time
guard skips the dense n x n shortest paths and it returns x0. trusted_lmds (landmark_trusted_mds.py)
runs the paths from 400 landmarks only (about 0.5 s at 5,000 nodes).

probe.py (fresh process, one thread, 5 s) runs, on the same 18 instances x 2 noise models as the start
scan: reviewed and trusted_lmds everywhere, and trusted_mds where its full paths fit (n <= 2,000), as a
check that landmarks lose nothing. All are run fresh, in rotating order, so every change is paired
under the same machine load. Same gap and decision rules as the start scan (README).

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/starts/08-start-ideas/run.py --only landmark_scan   # about 9 minutes
    python -B experiments/starts/08-start-ideas/run.py --only landmark_scan --plot-only
"""

import argparse
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.common import (  # noqa: E402
    BLUE, MAGENTA, TEXT, YELLOW, folder, read_csv, save, style, titled_figure, write_csv,
)

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("start_scan08", HERE / "start_scan.py")
scan = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(scan)

STARTS = ("reviewed", "trusted_lmds", "trusted_mds")
COLORS = {"reviewed": BLUE, "trusted_lmds": MAGENTA, "trusted_mds": YELLOW}
FULL_PATHS_UP_TO = 2000          # trusted_mds's time guard skips it above about this size at 5 s


def starts_for(config):
    n = int(config.split("-")[1])
    return STARTS if n <= FULL_PATHS_UP_TO else STARTS[:2]


def measure(tables, only_configs):
    rows = []
    for noise in scan.NOISES:
        reference = scan.truth_local(noise)
        for k, (config, seed) in enumerate((c, s) for c in only_configs for s in scan.SEEDS):
            name = f"{config}-s{seed}"
            path = scan.SYNTHETIC / f"instances{scan.suffix(noise)}" / f"{name}.npz"
            if not path.exists():
                raise SystemExit(f"{path} missing: run experiment 07's generate and accuracy parts first")
            mine = starts_for(config)
            for start in mine[k % len(mine):] + mine[:k % len(mine)]:
                result = scan.run_probe(path, start)
                gap = 100.0 * (result["objective"] / reference[name] - 1.0)
                rows.append({"name": name, "config": config, "noise": noise, "truth_local": reference[name],
                             "gap_pct": gap, **{f: result[f] for f in scan.FIELDS if f in result}})
                write_csv(tables / "landmark-scan.csv", rows, scan.FIELDS)
                print(f"  {noise[:4]} {name:<11} {start:<12} {result['seconds']:5.2f} s  "
                      f"start {result['start_seconds']:4.2f} s  gap {gap:+6.2f}%", flush=True)


def plot(summary, figures):
    fig, axes = titled_figure(
        "08  Landmark scan: gap to the truth's local minimum, reviewed start against landmark trusted MDS",
        "Process: probe.py, fresh process, one thread, 5 s; 3 seeds x 2 noise models per configuration. "
        "Bars: median; lines: range. Full trusted_mds only at n <= 2,000.",
        size=(12, 6))
    ax = axes[0][0]
    configs = [c for c in scan.CONFIGS if any(r["config"] == c for r in summary)]
    width = 0.8 / len(STARTS)
    for k, start in enumerate(STARTS):
        mine = {r["config"]: r for r in summary if r["start"] == start}
        xs = np.arange(len(configs)) + (k - (len(STARTS) - 1) / 2) * width
        pick = lambda key: [float(mine[c][key]) if c in mine else np.nan for c in configs]  # noqa: E731
        ax.bar(xs, pick("gap_median"), width, color=COLORS[start], label=start, zorder=2)
        ax.vlines(xs, pick("gap_min"), pick("gap_max"), color=TEXT, linewidth=0.8, zorder=3)
    ax.axhline(0, color=TEXT, linewidth=1)
    ax.set_xticks(np.arange(len(configs)), configs)
    ax.set_ylabel("% above truth-local objective")
    ax.legend(frameon=False, fontsize=9, ncols=len(STARTS), loc="upper left", bbox_to_anchor=(0, -0.08))
    style(ax)
    save(fig, figures / "landmark-scan.png", top=0.86)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--configs", nargs="+", choices=scan.CONFIGS, default=list(scan.CONFIGS))
    args, _ = parser.parse_known_args(argv)
    _, tables, figures = folder(__file__)
    if not args.plot_only:
        measure(tables, args.configs)
    summary = scan.summarize(read_csv(tables / "landmark-scan.csv"), STARTS)
    write_csv(tables / "landmark-scan-summary.csv", summary, list(summary[0]))
    text = scan.markdown(summary)
    (tables / "landmark-scan.md").write_text(text, encoding="utf-8")
    print(text)
    plot(summary, figures)


if __name__ == "__main__":
    main()
