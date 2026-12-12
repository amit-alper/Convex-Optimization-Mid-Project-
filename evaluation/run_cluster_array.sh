#!/usr/bin/env bash
# The measurements of run_cluster.sh, split into a SLURM job array: one task per public instance,
# then one final job that merges and plots. With free nodes it takes minutes instead of about an hour.
#
# Each array task gets its own CPUs (2: the course runner and the solver process) and, for its
# instance, runs
#   1. experiments.pipelines.benchmark on our solver, both baselines and their import-only controls, at 5 s and
#      20 s, REPEATS times: evaluation/results/tables/resources-<tag>-<instance>-r<k>.csv
#   2. experiments.pipelines.objective_vs_time --record-only: the traces of our solver and both baselines,
#      into evaluation/results/objective-vs-time-<tag>/traces/
# The final job starts once every task has ended (successfully or not) and
#   3. scores all traces into objective-vs-time-{short,long}.csv (a missing trace is recorded then),
#   4. draws the loss curves (loss_curves.py) into objective-vs-time-<tag>/loss-curves/,
#   5. summarizes time and memory (plot.py) into evaluation/results/summary-<tag>/.
#
# Tasks can share a node: their cores are separate, but cache and memory bandwidth are shared, so
# timings are a little noisier than in the sequential run_cluster.sh. Set EXCLUSIVE=1 to give
# each task a whole node (no sharing, but tasks wait for free nodes).
#
# ONE_NODE=1 (the most uniform measurements) instead submits a single job on one node of one
# hardware type (CONSTRAINT, default wadi, the type of the earlier sequential runs). It reserves
# one physical core per instance (2 CPUs: both hyperthreads, so no other job shares the core) and
# runs the instances at once, each worker pinned with taskset to its own core, spread over the
# node's L3 caches and sockets (evaluation/core_layout.py). Then, in the same job, it runs the final
# step and, with COMPARE_WITH=<tag of an earlier run>, evaluation/compare_runs.py against that run.
# SLURM packs the reserved cores together, so several workers can share an L3 cache; SPREAD=k
# reserves k cores per worker (the extra ones stay idle) so the workers can sit farther apart.
# With EXCLUSIVE=1 it takes the whole node (also no other users' jobs, but waits for an idle node).
#     ONE_NODE=1 SPREAD=2 REPEATS=5 COMPARE_WITH=wadi-05-32916625-20261212-173607 bash evaluation/run_cluster_array.sh
#
# Run from the repository root on the login node; it submits the jobs and prints their ids:
#     bash evaluation/run_cluster_array.sh
#     DRY_RUN=1 bash evaluation/run_cluster_array.sh          # print the sbatch commands only
#     REPEATS=5 PARTITION=medium bash evaluation/run_cluster_array.sh
#     INSTANCES="B_1.npz C_1.npz" bash evaluation/run_cluster_array.sh   # a subset
# Settings (environment variables): REPEATS (default 3), PARTITION (default short), EXCLUSIVE,
# ONE_NODE, SPREAD (ONE_NODE: cores reserved per worker, default 1), CONSTRAINT (node type; ONE_NODE
# default wadi, set it empty for any), COMPARE_WITH,
# INSTANCES (default: all 12 public instances), PYTHON (default .venv/bin/python, else python3),
# RESULTS (default evaluation/results).
#
# The task and final modes are run by SLURM; they can also be run by hand to test, for example
#     MODE=task TASK=0 TAG=test REPEATS=1 RESULTS=/tmp/eval bash evaluation/run_cluster_array.sh
#     MODE=final TAG=test RESULTS=/tmp/eval bash evaluation/run_cluster_array.sh
#     MODE=node TAG=test REPEATS=1 INSTANCES="A_1.npz A_2.npz" RESULTS=/tmp/eval bash evaluation/run_cluster_array.sh
#
#SBATCH --job-name=localization-array
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:40:00

set -euo pipefail

# Under sbatch the script runs from a spool copy; SLURM_SUBMIT_DIR is where it was submitted from.
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
if [[ ! -f solver.py || ! -d course_package/public ]]; then
    echo "run from the repository root (needs solver.py and course_package/public/)" >&2
    exit 1
fi

MODE="${MODE:-submit}"
REPEATS="${REPEATS:-3}"
RESULTS="${RESULTS:-evaluation/results}"
if [[ -z "${PYTHON:-}" ]]; then
    if [[ -x .venv/bin/python ]]; then PYTHON=.venv/bin/python; else PYTHON=python3; fi
fi
if [[ -n "${INSTANCES:-}" ]]; then
    read -r -a LIST <<< "$INSTANCES"
else
    mapfile -t LIST < <(cd course_package/public && ls -1 -- *.npz | sort)
fi

# One math-library thread, as the course runner sets for the solver process.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg

TRACED=(solver.py solvers/baselines/mds_pgd.py solvers/baselines/levenberg_marquardt.py)
CONTROLS=evaluation/import_only
SOLVERS=("${TRACED[@]}"
         "$CONTROLS/final_imports.py" "$CONTROLS/mds_pgd_imports.py" "$CONTROLS/levenberg_marquardt_imports.py")

SCRIPT=evaluation/run_cluster_array.sh
LOGS="$RESULTS/logs"

case "$MODE" in
submit)
    TAG="$([[ -n "${ONE_NODE:-}" ]] && echo node || echo array)-$(date +%Y%m%d-%H%M%S)"
    mkdir -p "$LOGS"
    COMMON=(--partition="${PARTITION:-short}" --parsable
            --export="ALL,TAG=$TAG,REPEATS=$REPEATS,RESULTS=$RESULTS,PYTHON=$PYTHON,INSTANCES=${LIST[*]},COMPARE_WITH=${COMPARE_WITH:-}")
    if [[ -n "${ONE_NODE:-}" ]]; then
        workers=${#LIST[@]}
        NODE_OPTS=(--job-name=localization-node --nodes=1 --ntasks=1 --cpus-per-task=$(( 2 * ${SPREAD:-1} * workers ))
                   --mem=$(( 3 * workers ))G --time=01:00:00 --output="$LOGS/$TAG.log")
        constraint="${CONSTRAINT-wadi}"
        [[ -n "$constraint" ]] && NODE_OPTS+=(--constraint="$constraint")
        [[ -n "${EXCLUSIVE:-}" ]] && NODE_OPTS+=(--exclusive)
        if [[ -n "${DRY_RUN:-}" ]]; then
            echo "MODE=node sbatch ${COMMON[*]} ${NODE_OPTS[*]} $SCRIPT"
            echo "tag $TAG, ${#LIST[@]} instance(s): ${LIST[*]}"
            exit 0
        fi
        NODE_ID=$(MODE=node sbatch "${COMMON[@]}" "${NODE_OPTS[@]}" "$SCRIPT")
        NODE_ID=${NODE_ID%%;*}
        echo "tag $TAG: single-node job $NODE_ID (${#LIST[@]} instances on one ${constraint:-any} node)"
        echo "log: $LOGS/$TAG.log (workers: $LOGS/$TAG-worker-*.log); follow with: squeue -u \$USER"
        exit 0
    fi
    TASK_OPTS=(--array="0-$(( ${#LIST[@]} - 1 ))" --output="$LOGS/$TAG-task-%a.log")
    [[ -n "${EXCLUSIVE:-}" ]] && TASK_OPTS+=(--exclusive)
    [[ -n "${CONSTRAINT:-}" ]] && TASK_OPTS+=(--constraint="$CONSTRAINT")
    FINAL_OPTS=(--job-name=localization-array-final --time=01:00:00 --output="$LOGS/$TAG-final.log")
    if [[ -n "${DRY_RUN:-}" ]]; then
        echo "MODE=task  sbatch ${COMMON[*]} ${TASK_OPTS[*]} $SCRIPT"
        echo "MODE=final sbatch ${COMMON[*]} ${FINAL_OPTS[*]} --dependency=afterany:<array job> $SCRIPT"
        echo "tag $TAG, ${#LIST[@]} instance(s): ${LIST[*]}"
        exit 0
    fi
    # --parsable prints "jobid" or, on a multi-cluster site, "jobid;cluster": keep the id only.
    ARRAY_ID=$(MODE=task sbatch "${COMMON[@]}" "${TASK_OPTS[@]}" "$SCRIPT")
    ARRAY_ID=${ARRAY_ID%%;*}
    FINAL_ID=$(MODE=final sbatch "${COMMON[@]}" "${FINAL_OPTS[@]}" --dependency="afterany:$ARRAY_ID" "$SCRIPT")
    FINAL_ID=${FINAL_ID%%;*}
    echo "tag $TAG: array job $ARRAY_ID (${#LIST[@]} tasks: ${LIST[*]}), final job $FINAL_ID"
    echo "logs in $LOGS/$TAG-*.log; follow with: squeue -u \$USER"
    ;;

task)
    TASK="${TASK:-${SLURM_ARRAY_TASK_ID:?MODE=task needs SLURM_ARRAY_TASK_ID or TASK}}"
    INSTANCE="${LIST[$TASK]:?no instance for task $TASK}"
    NAME="${INSTANCE%.npz}"
    TABLES="$RESULTS/tables"
    TRACES="$RESULTS/objective-vs-time-$TAG"
    mkdir -p "$TABLES" "$TRACES"
    {
        echo "tag: $TAG"
        echo "instance: $INSTANCE (task $TASK, job ${SLURM_JOB_ID:-local})"
        echo "date: $(date -Iseconds)"
        echo "host: $(hostname)"
        echo "python: $("$PYTHON" --version 2>&1)"
        "$PYTHON" -c "import numpy, scipy; print('numpy:', numpy.__version__); print('scipy:', scipy.__version__)"
        echo "git: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
        # nproc would follow OMP_NUM_THREADS=1; the kernel's list is the real set.
        echo "cpus allowed: $(awk '/^Cpus_allowed_list/ {print $2}' /proc/self/status)"
        lscpu 2>/dev/null | grep -E "Model name|^CPU\(s\)|MHz" || true
    } > "$TABLES/machine-$TAG-$NAME.txt"

    for repeat in $(seq 1 "$REPEATS"); do
        echo "== $INSTANCE, repeat $repeat/$REPEATS: official objective, time and memory"
        "$PYTHON" -B -m experiments.pipelines.benchmark "${SOLVERS[@]}" --only "$INSTANCE" --run both \
            --output "$TABLES/resources-$TAG-$NAME-r$repeat.csv"
    done
    for run in short long; do
        echo "== $INSTANCE: trace, $run budget"
        "$PYTHON" -B -m experiments.pipelines.objective_vs_time "${TRACED[@]}" --only "$INSTANCE" --run "$run" \
            --output "$TRACES" --record-only
    done
    ;;

final)
    TABLES="$RESULTS/tables"
    TRACES="$RESULTS/objective-vs-time-$TAG"
    shopt -s nullglob
    CSVS=("$TABLES"/resources-"$TAG"-*.csv)
    expected=$(( ${#LIST[@]} * REPEATS ))
    echo "== $TAG: ${#CSVS[@]} of $expected benchmark CSVs"
    for instance in "${LIST[@]}"; do
        found=("$TABLES"/resources-"$TAG"-"${instance%.npz}"-r*.csv)
        (( ${#found[@]} == REPEATS )) || echo "   missing: ${instance%.npz} has ${#found[@]} of $REPEATS"
    done

    # Score every trace (recording any a failed task left missing) and draw both kinds of figure.
    for run in short long; do
        echo "== objective against time, $run budget"
        "$PYTHON" -B -m experiments.pipelines.objective_vs_time "${TRACED[@]}" --only "${LIST[@]}" --run "$run" \
            --output "$TRACES"
    done
    echo "== loss curves"
    "$PYTHON" -B evaluation/loss_curves.py "$TRACES"
    if (( ${#CSVS[@]} )); then
        echo "== time and memory"
        "$PYTHON" -B evaluation/plot.py "${CSVS[@]}" --out "$RESULTS/summary-$TAG"
    fi
    echo "Done. Loss curves: $TRACES/loss-curves/type-{A,B,C,D}.png"
    echo "      Time and memory: $RESULTS/summary-$TAG/figures/time-memory.png and tables/"
    ;;

node)
    # All instances at once on this node: one worker per physical core, pinned with taskset.
    mkdir -p "$LOGS"
    mapfile -t CORES < <("$PYTHON" -B evaluation/core_layout.py "${#LIST[@]}" --show)
    workers=${#CORES[@]}
    (( workers )) || { echo "no usable cores" >&2; exit 1; }
    echo "== $TAG on $(hostname): ${#LIST[@]} instance(s) on $workers worker core(s), REPEATS=$REPEATS"
    pids=()
    for (( w = 0; w < workers; w++ )); do
        (
            # A worker takes instances w, w + workers, ...: one each when there are enough cores.
            for (( t = w; t < ${#LIST[@]}; t += workers )); do
                echo "== worker $w: ${LIST[$t]} on cpus ${CORES[$w]}"
                MODE=task TASK=$t taskset -c "${CORES[$w]}" bash "$SCRIPT" || echo "!! ${LIST[$t]} failed"
            done
        ) > "$LOGS/$TAG-worker-$w.log" 2>&1 &
        pids+=($!)
    done
    for pid in "${pids[@]}"; do wait "$pid"; done
    grep -h '^!!' "$LOGS/$TAG"-worker-*.log || echo "== all workers finished"

    MODE=final bash "$SCRIPT"
    if [[ -n "${COMPARE_WITH:-}" ]]; then
        echo "== comparison with $COMPARE_WITH"
        "$PYTHON" -B evaluation/compare_runs.py "$COMPARE_WITH" "$TAG" --tables "$RESULTS/tables"
    fi
    ;;

*)
    echo "unknown MODE=$MODE (submit, task, final or node)" >&2
    exit 1
    ;;
esac
