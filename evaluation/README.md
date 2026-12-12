# Evaluation of the submitted solver

Measures what the slides need for the submitted solver (`solver.py`) and the two course baselines
(`solvers/baselines/mds_pgd.py`, `solvers/baselines/levenberg_marquardt.py`) on the 12 public instances:
the objective, wall time and memory as graded, and the objective against time.

## Run

On a cluster or quiet machine, from the repository root, with the requirements installed (`.venv/` is used if present):

```sh
sbatch evaluation/run_cluster.sh            # SLURM (submit from the repository root)
bash evaluation/run_cluster.sh              # or directly
REPEATS=5 PYTHON=python3 bash evaluation/run_cluster.sh
```

Then, anywhere with the CSVs:

```sh
python -B evaluation/plot.py
```

About 65 minutes for 3 repeats. The SLURM header asks for 2 CPUs (runner and solver process), 4 GB and 3 hours.

### What the remote machine needs

Easiest: `git clone` the repository (the course package is included) and `pip install -r requirements.txt`.
Without Git, copy these from the repository root, keeping the folder layout (about 2 MB):

```
solver.py  requirements.txt  solvers/  course_package/  pipelines/  visualization/  evaluation/
```

`course_package/` holds the course runner and the 12 public instances. `visualization/` is imported by the
trace recorder. Git itself is optional: without it the CSVs leave the commit column empty.

### Plots from the archived benchmark

The archived final benchmark (`docs/benchmarks/final-4944b15/`, our solver at `4944b15` and both baselines,
one run per call, WSL) uses the same CSV format. It has no import-only controls, so its memory row shows raw
peak memory, and it has no objective-against-time traces:

```sh
python -B evaluation/plot.py docs/benchmarks/final-4944b15/official.csv --out evaluation/results/archive-4944b15
```

## How time and memory are measured

- **Calls** go through the course runner, as in grading: a fresh process per call, one CPU thread, seed 0.
- **Wall time** needs no correction. The runner imports the solver file (NumPy, SciPy, our code) before it starts the clock, and times only `solver(param, max_time)`.
- **Memory** is the process's peak resident memory, which includes Python, NumPy, SciPy, our modules and the loaded instance. Each solver has an import-only control in `import_only/` that loads exactly the same modules and instance and returns `x0` at once. *Solving memory* = the solver's peak minus the median peak of its control on the same instance and budget. The CSVs keep all three numbers: `peak_memory_mb`, `import_memory_mb`, `solve_memory_mb`.

## Outputs (`evaluation/results/`)

| File | Made by | Contents |
| --- | --- | --- |
| `tables/resources-<tag>-r<k>.csv` | `run_cluster.sh` → `pipelines.benchmark` | one row per call: objective, `runtime_s`, `peak_memory_mb`, status |
| `tables/machine-<tag>.txt` | `run_cluster.sh` | host, CPU, Python, NumPy and SciPy versions, commit |
| `objective-vs-time-<tag>/objective-vs-time-{short,long}.csv` | `run_cluster.sh` → `pipelines.objective_vs_time` | objective against elapsed time per solver and instance, with PNG/PDF plots and the recorded traces |
| `tables/summary.csv` | `plot.py` | time and memory per instance type, budget and solver: median, min, max |
| `tables/per-instance.csv` | `plot.py` | objective, time and memory per instance, budget and solver (median over repeats), and the objective divided by the better baseline's |
| `figures/time-memory.png` / `.pdf` | `plot.py` | wall time and solving memory per instance type A–D, our solver against both baselines |

The objective-against-time traces run in-process and copy snapshots while solving, so their timing is
diagnostic; the resources CSVs hold the official objective, time and memory.
