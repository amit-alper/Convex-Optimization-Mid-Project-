#!/usr/bin/env bash
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
python="$repo/.venv/bin/python"
export POLISH_CPU="${POLISH_CPU:-2}"
export POLISH_MPL_CACHE="$here/.matplotlib"

load_environment() {
  source "$release/experiments/lbfgsb_polish/environment.sh"
  export PYTHONPATH="$release:$release/solvers:$release/course_package"
}

run_benchmark() {
  taskset -c "$POLISH_CPU" "$python" -B -m pipelines.benchmark "$@"
}

mode=${1:-primary}
if [[ $mode == primary ]]; then
  work=$(mktemp -d "${TMPDIR:-/tmp}/localization-final.XXXXXXXX")
  printf '%s\n' "$work" > "$here/worktrees-location.txt"
  release="$work/release"
  original="$work/original"
  git clone --shared --no-checkout "$repo" "$work/repo"
  git -C "$work/repo" worktree add --detach "$release" 4944b15162ebdd36893270133fed2ee494632435
  git -C "$work/repo" worktree add --detach "$original" 3153ccd49b693709d816eba9da4a37263cedfd8c
else
  work=$(cat "$here/worktrees-location.txt")
  release="$work/release"
  original="$work/original"
fi

cd "$release"
load_environment
arms=(
  "$release/solvers/mds_pgd.py"
  "$release/solvers/levenberg_marquardt.py"
  "$original/solvers/gnc_v5.py"
  "$release/solvers/gnc_v5_lbfgsb.py"
  "$release/solvers/gnc_v5_lbfgsb_combined_lifting.py"
)
keys=(mds_pgd lm gnc_v5 lbfgsb combined)

if [[ $mode == followup ]]; then
  instance=$2
  budget=$3
  control=$4
  for i in 0 1 2 3; do
    if [[ ${keys[i]} == "$control" ]]; then
      label="${instance%.npz}-$budget-$control"
      run_benchmark "${arms[i]}" "${arms[4]}" --only "$instance" --run "$budget"         --output "$here/followup/$label-control-first.csv"
      run_benchmark "${arms[4]}" "${arms[i]}" --only "$instance" --run "$budget"         --output "$here/followup/$label-release-first.csv"
      exit 0
    fi
  done
  printf 'Unknown control %s\n' "$control" >&2
  exit 2
elif [[ $mode != primary ]]; then
  printf 'Unknown mode %s\n' "$mode" >&2
  exit 2
fi

mkdir "$here/preflight" "$here/primary"
for root in "$release" "$original"; do
  test -z "$(git -C "$root" status --porcelain)"
  taskset -c "$POLISH_CPU" "$python" -B "$here/verify_imports.py" course "$root/course_package"     > "$here/preflight/course-${root##*/}.json"
done
cmp "$here/preflight/course-release.json" "$here/preflight/course-original.json"

printf 'arm\tsolver\tcommit\n' > "$here/solvers.tsv"
for i in "${!arms[@]}"; do
  solver=${arms[i]}
  tree=$(dirname "$(dirname "$solver")")
  alternate=$original
  if [[ $tree == "$original" ]]; then alternate=$release; fi
  commit=$(git -C "$tree" rev-parse HEAD)
  taskset -c "$POLISH_CPU" "$python" -B "$here/verify_imports.py"     imports "$release/course_package" "$solver" "$tree" "$alternate" "${keys[i]}"     > "$here/preflight/imports-${keys[i]}.json"
  printf '%s\t%s\t%s\n' "${keys[i]}" "$solver" "$commit" >> "$here/solvers.tsv"
  printf 'Verified %s at %s\n' "${keys[i]}" "$commit"
done
taskset -c "$POLISH_CPU" "$python" -B -c '
import json, os, platform, sys
from datetime import datetime, timezone
import numpy, scipy, matplotlib
print(json.dumps(dict(
    start_utc=datetime.now(timezone.utc).isoformat(),
    python=sys.version, executable=sys.executable, numpy=numpy.__version__,
    scipy=scipy.__version__, matplotlib=matplotlib.__version__,
    platform=platform.platform(), affinity=sorted(os.sched_getaffinity(0)),
    environment={k: os.environ[k] for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
        "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")}
), indent=2))
' > "$here/preflight/environment.json"
if command -v lscpu >/dev/null; then lscpu > "$here/preflight/lscpu.txt"; fi
printf 'Preflight passed. All 12 instances and the course files are byte-identical.\n'

case_id=0
n=${#arms[@]}
for path in course_package/public/*.npz; do
  instance=${path##*/}
  for budget in short long; do
    order=()
    for ((offset=0; offset<n; offset++)); do
      index=$(((case_id + offset) % n))
      order+=("${arms[index]}")
    done
    printf 'Primary case %d/24 %s %s\n' "$((case_id + 1))" "$instance" "$budget"
    run_benchmark "${order[@]}" --only "$instance" --run "$budget"       --output "$here/primary/${instance%.npz}-$budget.csv"
    case_id=$((case_id + 1))
  done
done
test "$case_id" -eq 24
printf 'Primary matrix complete.\n'
