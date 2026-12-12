#!/usr/bin/env bash
# Everything the slides need for the submitted solver and the two course baselines:
#
# 1. Objective, wall time and peak memory, measured as in grading: experiments.pipelines.benchmark (the course
#    runner: one fresh process per call, one CPU thread, peak memory sampled every 50 ms) on all
#    12 public instances at 5 s and 20 s, REPEATS times. One CSV per repeat in
#    evaluation/results/tables/resources-<tag>-r<k>.csv.
# 2. Objective against time: experiments.pipelines.objective_vs_time records one trace per solver, instance
#    and budget and writes evaluation/results/objective-vs-time-<tag>/objective-vs-time-<run>.csv
#    (+ PNG/PDF). Traces run in-process, so their timing is diagnostic; part 1 has the official numbers.
#
# 3. Loss curves: loss_curves.py draws the curves of part 2, one figure per instance type, in
#    evaluation/results/objective-vs-time-<tag>/loss-curves/.
#
# Afterwards, plot.py writes summary.csv and per-instance.csv and the time/memory figure.
#
# Run from the repository root, either directly or through SLURM:
#     bash evaluation/run_cluster.sh
#     sbatch evaluation/run_cluster.sh
# Settings (environment variables): REPEATS (default 3), PYTHON (default .venv/bin/python, else python3).
# Duration: about 16 minutes per repeat plus about 16 minutes of traces (3 repeats: about 65 minutes).
#
#SBATCH --job-name=localization-resources
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=03:00:00
#SBATCH --output=localization-resources-%j.log

set -euo pipefail

# Under sbatch the script runs from a spool copy; SLURM_SUBMIT_DIR is where it was submitted from.
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
if [[ ! -f solver.py || ! -d course_package/public ]]; then
    echo "run from the repository root (needs solver.py and course_package/public/)" >&2
    exit 1
fi

REPEATS="${REPEATS:-3}"
if [[ -z "${PYTHON:-}" ]]; then
    if [[ -x .venv/bin/python ]]; then PYTHON=.venv/bin/python; else PYTHON=python3; fi
fi

# One math-library thread, as the course runner sets for the solver process.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg

OUT=evaluation/results/tables
mkdir -p "$OUT"
TAG="$(hostname -s)-${SLURM_JOB_ID:-local}-$(date +%Y%m%d-%H%M%S)"

# Record the machine, so time and memory can be read against it.
{
    echo "tag: $TAG"
    echo "date: $(date -Iseconds)"
    echo "host: $(hostname)"
    echo "python: $("$PYTHON" --version 2>&1)"
    "$PYTHON" -c "import numpy, scipy; print('numpy:', numpy.__version__); print('scipy:', scipy.__version__)"
    echo "git: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
    # nproc would follow OMP_NUM_THREADS=1; the kernel's list is the real set.
    echo "cpus allowed: $(awk '/^Cpus_allowed_list/ {print $2}' /proc/self/status)"
    lscpu 2>/dev/null | grep -E "Model name|^CPU\(s\)|MHz" || true
} > "$OUT/machine-$TAG.txt"

# Submitted solver and the two course baselines, then one import-only control per solver: it loads
# the same modules (NumPy, SciPy, our code) and the instance, and returns x0 at once. plot.py
# subtracts its peak memory to get the memory used by solving. (Wall time needs no correction:
# the runner imports the solver file before it starts the clock.)
CONTROLS=evaluation/import_only
SOLVERS=(solver.py solvers/baselines/mds_pgd.py solvers/baselines/levenberg_marquardt.py
         "$CONTROLS/final_imports.py" "$CONTROLS/mds_pgd_imports.py" "$CONTROLS/levenberg_marquardt_imports.py")

for repeat in $(seq 1 "$REPEATS"); do
    echo "== repeat $repeat/$REPEATS: official objective, time and memory"
    "$PYTHON" -B -m experiments.pipelines.benchmark "${SOLVERS[@]}" --run both \
        --output "$OUT/resources-$TAG-r$repeat.csv"
done

# Objective against time for the slides: one recorded trace per solver, instance and budget,
# scored with the official objective. Writes objective-vs-time-{short,long}.csv, plots and traces.
TRACES="evaluation/results/objective-vs-time-$TAG"
for run in short long; do
    echo "== objective against time, $run budget"
    "$PYTHON" -B -m experiments.pipelines.objective_vs_time solver.py solvers/baselines/mds_pgd.py \
        solvers/baselines/levenberg_marquardt.py --run "$run" --output "$TRACES"
done

# Loss curves from those traces: one figure per instance type in $TRACES/loss-curves/.
echo "== loss curves"
"$PYTHON" -B evaluation/loss_curves.py "$TRACES"

echo "Done. Summarize and plot time and memory with:"
echo "    $PYTHON -B evaluation/plot.py"
echo "Loss curves: $TRACES/loss-curves/type-{A,B,C,D}.png"
