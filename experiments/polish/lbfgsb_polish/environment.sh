# Source from the repository root. Set POLISH_CPU to another available logical CPU if needed.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg MPLCONFIGDIR="${POLISH_MPL_CACHE:-/tmp/optimizer-experiments-matplotlib}"
export PYTHONPATH="$PWD:$PWD/solvers:$PWD/course_package"

run_python() {
  taskset -c "${POLISH_CPU:-2}" .venv/bin/python -B "$@"
}
