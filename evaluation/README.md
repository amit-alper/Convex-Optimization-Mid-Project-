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
python -B evaluation/plot.py           # time and memory
python -B evaluation/loss_curves.py    # loss curves, from the newest objective-vs-time-* folder
```

About 65 minutes for 3 repeats. For a faster run, `run_cluster_array.sh` splits the same work into a SLURM job array
(one task per instance, 2 CPUs each) and a final job that scores the traces and draws the loss curves and the
time and memory figure; with free nodes it takes about 10 minutes:

```sh
bash evaluation/run_cluster_array.sh             # on the login node: submits the array and the final job
DRY_RUN=1 bash evaluation/run_cluster_array.sh   # print the sbatch commands only
```

Its tables are `tables/resources-array-<date>-<instance>-r<k>.csv`, its traces and loss curves are in
`objective-vs-time-array-<date>/`, its time and memory summary is in `summary-array-<date>/` and its logs are in
`logs/`. Tasks may share a node (separate cores, shared cache and memory bandwidth), so timings are a little
noisier than in the sequential run; `EXCLUSIVE=1` gives each task a whole node.

For the most uniform measurements, `ONE_NODE=1` runs everything as one job on one node of one hardware type
(`CONSTRAINT`, default `wadi`): one reserved physical core per instance, each worker pinned with `taskset` and
spread over the node's L3 caches and sockets (`core_layout.py`). `SPREAD=2` reserves two cores per worker so the
workers can sit farther apart, and `EXCLUSIVE=1` takes the whole node. With `COMPARE_WITH=<tag>` the job ends by
comparing its medians with an earlier run (`compare_runs.py`), to check that running in parallel did not change
the measurements:

```sh
ONE_NODE=1 SPREAD=2 REPEATS=5 COMPARE_WITH=<sequential tag> bash evaluation/run_cluster_array.sh
python -B evaluation/compare_runs.py <sequential tag> <parallel tag>    # or compare any two runs by hand
``` The SLURM header asks for 2 CPUs (runner and solver process), 4 GB and 3 hours.

### What the remote machine needs

Easiest: `git clone` the repository (the course package is included) and `pip install -r requirements.txt`.
Without Git, copy these from the repository root, keeping the folder layout (about 2 MB):

```
solver.py  requirements.txt  solvers/  course_package/  experiments/  visualization/  evaluation/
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
| `tables/resources-<tag>-r<k>.csv` | `run_cluster.sh` → `experiments.pipelines.benchmark` | one row per call: objective, `runtime_s`, `peak_memory_mb`, status |
| `tables/machine-<tag>.txt` | `run_cluster.sh` | host, CPU, Python, NumPy and SciPy versions, commit |
| `objective-vs-time-<tag>/objective-vs-time-{short,long}.csv` | `run_cluster.sh` → `experiments.pipelines.objective_vs_time` | objective against elapsed time per solver and instance, with PNG/PDF plots and the recorded traces |
| `objective-vs-time-<tag>/loss-curves/type-{A,B,C,D}.png` / `.pdf` | `loss_curves.py` | loss curves per instance type: one column per instance, one row per budget; best official objective so far against time for our solver and both baselines, with our lifting stages shaded and the loss (squared, or Huber with its δ) in the title |
| `tables/summary.csv` | `plot.py` | time and memory per instance type, budget and solver: median, min, max |
| `tables/per-instance.csv` | `plot.py` | objective, time and memory per instance, budget and solver (median over repeats), and the objective divided by the better baseline's |
| `figures/time-memory.png` / `.pdf` | `plot.py` | wall time and solving memory per instance type A–D, our solver against both baselines |
| `final-positions-{short,long}/{A,B,C,D}_1.pdf` | `final_positions.py` | final sensor positions on A_1, B_1, C_1 and D_1, one panel per solver (both baselines, our solver), titled with the official loss; `positions-*.npz` keeps the returned positions |

The objective-against-time traces run in-process and copy snapshots while solving, so their timing is
diagnostic; the resources CSVs hold the official objective, time and memory.

## Loss curves

`loss_curves.py` reads the objective-against-time CSVs and traces from part 2 and draws one figure per
instance type. Each curve is the official objective of the best point found so far (what the solver
would return), on a log scale; the dot is the returned point. Every curve starts at t = 0 from the supplied
starting point `x0`, which every solver holds before it computes anything, and drops at the solver's first own
point: the gap before it is the time the solver spends building its starting layout (MDS-MAP takes longest). The y-range runs from just below the best
returned value to 20 times the worst one, so the gaps between the returned values are readable and
earlier, higher values enter from the top. The grey band covers the time our solver spends in its
lifting attempts (3D lift, height reductions, planar recovery); an attempt skipped for lack of time
draws no band. A thin bottom row shows the memory each solver uses for solving on each instance: its peak
minus that of its import-only control; the bar is the median over both budgets and all repeats and the error bar
spans their minimum to maximum (about 2 MB). The returned objective varies far less between runs (typically
0.015%, at most 1.4%), below a pixel on the log axes, so the curves carry no error bars. Memory comes from the same run's
`tables/resources-<tag>-*.csv` (`--memory TAG` takes it from another run). The import footprint (Python, NumPy,
SciPy and the solver's code) is listed in the row's heading: it differs between solvers (our solver imports more
of our code), so peak memory alone would rank them by their imports. Without import-only controls the row shows
peak memory, and without benchmark CSVs it is left out.

```sh
python -B evaluation/loss_curves.py evaluation/results/objective-vs-time-<tag>
python -B evaluation/loss_curves.py DIR --record --only B_1.npz --run short   # record missing traces first
```

Record traces on a quiet machine or through `run_cluster.sh`: on a loaded machine the solvers'
internal deadlines cut stages short (for example, the 20 s lift is skipped when less than 2 s remain).

## Final sensor positions

`final_positions.py` runs both baselines and our solver once through the course runner (as in grading) on the
first instance of each type and writes one PDF per instance: one panel per solver with the projected positions
it returned (sensors as dots, anchors as black diamonds, the box [0, 1]² as a thin frame), titled with the
solver's name and the official loss of those positions to three significant digits (squared, or Huber with
the instance's δ, as named in the figure title). The returned positions are saved next to the PDFs, so a
later call only redraws them; `--rerun` runs the solvers again. Run it on a quiet machine, for the same reason
as the traces.

```sh
python -B evaluation/final_positions.py                 # 20 s budget -> evaluation/results/final-positions-long/
python -B evaluation/final_positions.py --run short     # 5 s budget  -> evaluation/results/final-positions-short/
srun --cpus-per-task=2 --mem=4G python3 -B evaluation/final_positions.py --rerun   # on a cluster node
```
