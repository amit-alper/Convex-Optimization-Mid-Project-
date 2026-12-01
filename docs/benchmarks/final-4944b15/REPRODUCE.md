# Reproduce the final benchmark

Run from the project repository root with the existing `.venv` and the dependencies pinned in `requirements.txt`. Use an available logical CPU on a quiet machine. The archived run used CPU 2. The script verifies both checkouts and the child process import paths before the first solver call.

```bash
set -euo pipefail
repo=$(git rev-parse --show-toplevel)
saved="$repo/docs/benchmarks/final-4944b15"
fresh=$(mktemp -d "$repo/results/final-replay.XXXXXXXX")
cp "$saved"/{run_benchmark.sh,verify_imports.py,analyze.py,plots.py} "$fresh/"
cp -a "$saved/references" "$fresh/"

export POLISH_CPU="${POLISH_CPU:-2}"
bash "$fresh/run_benchmark.sh" primary > "$fresh/benchmark.log" 2>&1

"$repo/.venv/bin/python" -B "$fresh/analyze.py" targets > "$fresh/followup-targets.tsv"
while IFS=$'\t' read -r instance budget control; do
  bash "$fresh/run_benchmark.sh" followup "$instance" "$budget" "$control"
done < "$fresh/followup-targets.tsv" > "$fresh/followup.log" 2>&1

MPLBACKEND=Agg MPLCONFIGDIR="$fresh/.matplotlib" BENCHMARK_PYTHON="$repo/.venv/bin/python" \
  "$repo/.venv/bin/python" -B "$fresh/analyze.py" publish
(cd "$fresh" && sha256sum --check SHA256SUMS)
```

The arm revisions appear in `solvers.tsv`. The course CSV's `git_commit` field identifies the benchmark checkout. The original GNC-v5 entry point and its solver modules come from `3153ccd`. The course package is byte-identical across checkouts. Solver calls use the public interface without a trace recorder.

The 24 case CSVs in `primary/` preserve the original row order. Follow-ups run only for primary final-solver losses in this benchmark. A close comparison can warrant a follow-up when it determines a presentation claim. Keep follow-up samples separate from the original matrix.
