# Development guide

Use `main` to run the reviewed combined solver. The shared development base is `feature/team-integration`. Every teammate creates a task-specific `experiments/<experiment-name>` branch directly from its latest remote tip. The tagged research index includes the source revisions, numerical results and reproduction instructions for past experiments. [Project landing page](../README.md) · [Team research index](research/team-integration.md)

[Setup](#environment-and-course-smoke-test) · [Experiment branches](#start-an-experiment) · [Benchmarks](#run-and-compare-solvers) · [Figures](#visualize-a-public-instance) · [Trace viewers](#record-and-animate-an-optimization-trace) · [Tests and review](#test-and-submit-a-pull-request)

## Environment and course smoke test

Install Git and Python 3.12, then clone the repository. The supplied runner and 12 public instances are included. Run the commands in this guide from the repository root. The examples call the virtual environment's interpreter directly, so activation is optional. Use `-B` to avoid writing bytecode inside the course package.

```sh
git clone --branch main https://github.com/amit-alper/Convex-Optimization-Mid-Project-.git
cd Convex-Optimization-Mid-Project-
```

### WSL or Linux

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -B course_package/test_solver.py solvers/final/combined_solver.py --only B_1.npz --run short
```

### Windows PowerShell

Use a native Windows checkout. Check that `python --version` reports 3.12 before creating the environment. If you also use WSL, create a separate virtual environment in its checkout.

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B course_package/test_solver.py solvers/final/combined_solver.py --only B_1.npz --run short
```

Expect a row for `B_1.npz` with status `ok` and a finite objective. In either shell, `--run short` is 5 seconds, `--run long` is 20 seconds, and `--run both` tries both budgets. Omit `--only` to select all 12 public instances. The runner projects the returned positions and scores all measured edges. [Course interface and scoring](../course_package/README.md)

## Start an experiment

Choose an unused experiment name. From a clean checkout, the following creates a branch at the shared base and records its starting revision. The application, graph-analysis tools and experimental controls available on that branch are described in the [team research guide](research/team-integration.md).

```sh
git fetch origin
git switch --no-track -c experiments/my-algorithm origin/feature/team-integration
git rev-parse HEAD
```

To keep an ongoing experiment open, use a second worktree in place of the switch above. Give the new checkout its own virtual environment.

```sh
git worktree add --no-track -b experiments/my-algorithm ../opt-my-algorithm origin/feature/team-integration
cd ../opt-my-algorithm
```

Copy the runnable initialization-and-PGD template to start the examples below. Use `cp solvers/research/example_initialized_pgd.py solvers/my_algorithm.py` in WSL or `Copy-Item solvers/research/example_initialized_pgd.py solvers/my_algorithm.py` in PowerShell. Benchmark it against a named control, record the command and starting revision, and keep the implementation, tests and results together on the experiment branch.

## Repository layout

```
solver.py                      final submission entry point: imports solver from solvers/final/combined_solver.py
solvers/                       solver files: each defines solver(param, max_time)
  solver.py                    supplied-start control (returns a copy of x0)
  final/                       the submitted solver and the stages it is built from
    combined_solver.py         submitted solver: short lift at 5 s, repeated lift at 20 s
    gnc_pipeline.py            robust start + LM warm-up + GNC + polish (Adi's GNC-v5, see "Original GNC-v5" below)
    lbfgsb_polish.py           gnc_pipeline with L-BFGS-B as the final polish
    lifting.py                 lift into 3D along negative curvature, recover the plane
    short_lifting.py           5 s lifting policy
    repeated_lifting.py        20 s lifting policy with a second attempt
  baselines/                   course baselines and plain PGD
    mds_pgd.py                 baseline 1: MDS-MAP start + PGD
    levenberg_marquardt.py     baseline 2: Levenberg–Marquardt from x0
    pgd.py                     PGD from x0
  research/                    research solvers, ablations and templates (not submitted)
    trust_recycle.py           trusted MDS + trust-weighted recycled LM + official LM polish
    trusted_mds_lm.py          ablation: trusted MDS + official LM (no weighted cycles)
    mds_lm.py                  ablation: baseline MDS + official LM (no trust anywhere)
    trust_initializer.py       trust-aware start for the final solver (failed pilot, off by default)
    trust_initializer_trial.py its course-runner entry point
    example_initialized_pgd.py template: an initializer and an optimizer under one budget
  optimizers/                  standalone methods and steps used in solver recipes
    pgd.py                     run_pgd: projected gradient descent with Armijo backtracking
    levenberg_marquardt.py     run_lm: damped Gauss-Newton with Huber IRLS weights
    weighted_lm.py             LM with any IRLS weight rule, sparse LU or preconditioned CG steps
    edge_weighted_lm.py        standalone edge-weighted LM and a local solver adapter for research controls
    gnc.py                     graduated non-convexity (Geman–McClure) around weighted_lm
    bb_pgd.py                  projected gradient with Barzilai–Borwein steps
  initialization/              standalone starts and starts for budget-based solver recipes
    baseline_initialization.py from_x0, random_start, collapsed_start, mds_start
    mds.py                     MDS-MAP steps behind mds_start
    hop_mds.py                 MDS-MAP on hop counts, with landmarks
    rubber_band.py             anchored harmonic embedding, then spread
    trusted_mds.py             trusted_mds_start: MDS with shortest paths over lengths d / w
    trusted_starts.py          trusted start adapters and candidate selection for recipe experiments
  core/
    derivatives.py             Model: residuals, gradient, sparse Jacobian, Huber weights
    weights.py                 IRLS weight rules (squared, Huber, Geman–McClure)
    budget.py                  Budget: internal deadline, best projected point so far, sub-budgets
    pipeline.py                run a start and a list of steps under one Budget
    features.py                anchor_spread (collinear anchors), anchor_detour (holes)
    weighted.py                WeightedModel: Model with a fixed weight per edge
    trust.py                   edge scoring, masks and weight rules for trust experiments
    budget_lite.py             compatibility budget used by standalone trust and recipe tests
  refinement/
    recycle.py                 trust-weighted recycling schedule ending in an official polish
    prune.py                   pruning schedule for the refinement ablations
    steps.py                   optional trust-weighted recipe steps
  graph/                       truth-free analysis of the measurement graph (no positions needed)
    structure.py               triangles, components, hops to anchors, trilateration rounds
    triangles.py               triangle-inequality slack and violated-triangle fraction per edge
    agreement.py               displacement between solutions, residual outliers, per-edge losses
  outliers/                    ensemble outlier score per edge (see docs/outlier-ensemble.md)
    registry.py                DETECTORS and DEFAULT_WEIGHTS: the one place to add a detector
    ensemble.py                score_edges -> combined score, categories, weights
    context.py                 EdgeContext: instance, cached triangles, optional positions
    *_detectors.py             triangle, length, and residual detectors
experiments/pipelines/         command-line tools that run and analyze solver files
  benchmark.py                 compare solver files on the public instances (CSV)
  record_trace.py              record a solver's convergence trace (NPZ) and render its HTML viewer
  trace_diagnostics.py         report trace scores and edge losses against the collapsed reference
  values.py                    run solvers in parallel; keep and score values in a JSON file
  inspect_run.py               per-step objectives and residual histogram of a budget-based solver
  convergence_trace.py         the shared Trace format
  paths.py                     repository locations (ROOT, COURSE, RESULTS, SOLVERS)
  graph_report.py              Markdown report of graph properties, optionally against solver results
  outlier_report.py            Markdown report of each outlier detector and the ensemble
  synthetic.py                 synthetic instances in the course format, with true positions (experiments/07)
visualization/
  visualize.py                 static PNG of an instance and solver results
  render_trace.py              redraw a saved trace as an HTML viewer or GIF
  trace_viewer.html            viewer template
  trajectory_viewer.html       elapsed-time comparison and 3D playback template
examples/                      artificial_trace.py and pgd_trace.py demonstrations
experiments/                   numbered graph and trust studies, lifting and solver experiments
tests/                         Python unittest suite and JavaScript trajectory viewer tests
course_package/                supplied runner, official objective, projection, and public instances (use as supplied)
results/                       local outputs and tracked results/NN-name/ experiment archives
```

Run every command from the repository root. Tools in `experiments/pipelines/`, `visualization/`, and `examples/` run as modules, for example `python -B -m experiments.pipelines.benchmark`. Solver files are passed as paths such as `solvers/baselines/pgd.py`.

### Where to put your code

The course runner makes the supplied course package and the solver file's own folder available to the solver. Inside `solvers/`, import the shared packages directly, as in `from optimizers.pgd import run_pgd`, `from initialization.baseline_initialization import mds_start`, and `from core.derivatives import Model`. Do not import from `experiments/pipelines/` or `visualization/` in solver code, because they are not on the grader's path.

| You are adding | Put it in | It provides |
| --- | --- | --- |
| A new optimization algorithm | `solvers/optimizers/<method>.py` | `run_<method>(param, max_time, *, x0=None, record=None)` |
| A new starting point | `solvers/initialization/<family>.py` | a function that takes `param` and returns a projected `(param.n, param.q)` array |
| Math shared by several optimizers | `solvers/core/` | helpers such as `Model` |
| Analysis of the measurement graph | `solvers/graph/` | functions of `n`, `edges`, `dist` and anchors |
| An outlier detector | `solvers/outliers/<family>_detectors.py`, listed in `registry.py` | `detector(ctx)` returning one score per edge in [0, 1] or nan |
| A runnable method to benchmark | `solvers/research/<name>.py` (with the `sys.path` line) | `solver(param, max_time)`, plus `solve(param, max_time, *, record=None)` for traces |

Files in subfolders such as `solvers/baselines/` start with a short `sys.path` line that puts `solvers/` on the path, so the course runner can run them directly; copy it into new solver files there. Keep the solver files short. An entry point can choose an initializer and an optimizer and split the time budget, as `solvers/baselines/mds_pgd.py` and `solvers/research/example_initialized_pgd.py` do. Put the algorithm in `optimizers/` so other solver files can reuse it. Add tests in `tests/`. A test puts `SOLVERS` from `experiments/pipelines/paths.py` on `sys.path` before importing solver modules, as `tests/test_pgd.py` does.

## Solver interfaces

- **Initializer** `initialize(param, max_time)` returns a finite positions array of shape `(param.n, param.q)`, including anchors. Read `param` without mutating it and return within `max_time` seconds.
- **Optimizer** `solve(param, max_time, *, record=None)` returns the same shape and honors the same deadline. Optimizers that accept a supplied start can take an optional `x0` keyword. For example, `run_pgd(param, remaining, x0=positions)` projects and copies the supplied start. Omitting `x0` uses `param.x0` as before.
- **Official entry point** `solver(param, max_time)` is what the grader, benchmark, and static visualization call. For a trace-compatible solver, it can simply return `solve(param, max_time)`. Diagnostic recording is enabled only when `experiments/pipelines/record_trace.py` supplies a callback.

The example initializer uses the existing collapsed reference. The example solver gives initialization up to one fifth of the total budget, subtracts the time actually used, and passes the remaining time and the returned positions to PGD. Its diagnostic timestamps include initialization time. Copy the example and replace its initializer or optimizer to try your own method.

## Verify the starting-point solver

`solvers/solver.py` implements the course interface `solver(param, max_time)` and returns a copy of `param.x0`. Run it on all 12 public instances with both time limits from the repository root.

On Linux, macOS, or WSL:

```sh
.venv/bin/python -B course_package/test_solver.py solvers/solver.py --run both
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -B course_package/test_solver.py solvers/solver.py --run both
```

Expect 24 rows with status `ok` and finite objectives, one run per instance at each time limit (5 and 20 seconds). To check the objective values, repeat the command with `course_package/example_solver.py` in place of `solvers/solver.py`. The `objective` column should match for every instance and run.

## Run and compare solvers

Compare the original GNC-v5 control with the reviewed combined solver in one short public case. To test a new experiment, substitute your solver file for either entry. On Linux or WSL, run this from the repository root.

```sh
.venv/bin/python -B -m experiments.pipelines.benchmark solvers/final/gnc_pipeline.py solvers/final/combined_solver.py --only B_1.npz --run short --output results/combined-B_1.csv
```

In Windows PowerShell, run the following.

```powershell
.\.venv\Scripts\python.exe -B -m experiments.pipelines.benchmark solvers/final/gnc_pipeline.py solvers/final/combined_solver.py --only B_1.npz --run short --output results/combined-B_1.csv
```

Pass one or more solver files before the options. Omit `--only` to run all public instances. Use `--run short` for 5 seconds, `--run long` for 20 seconds, or `--run both` for both budgets. Both is the default.

The terminal shows the projected objectives side by side for each instance and budget. Lower is better. Open the CSV to compare `objective`, `runtime_s`, `peak_memory_mb`, and `status` for the same instance and budget. The official runner measures the solver call and projects the returned positions before scoring. A failed trial has a blank objective. A status of `invalid` means the solver returned on time but produced no finite projected objective.

The frozen five-solver benchmark has its own revision, sequential trial order and CPU settings. Create `results/` before using its replay instructions on a fresh clone. [Published results](benchmarks/final-4944b15/REPORT.md) · [Replay protocol](benchmarks/final-4944b15/REPRODUCE.md)

The CSV also records the runner seed (0), Git commit and working-tree state, and Python, NumPy, and platform versions. Use a fresh CSV name for each run. On `main`, Git ignores `results/`. The integration branch also tracks selected research results.

## Benchmark a standalone initializer

Save this starter as `solvers/my_initializer.py` and replace `initialize` with your method. The benchmark calls `solver`, which returns the initialized coordinates as soon as initialization finishes.

```python
def initialize(param, max_time):
    return param.x0.copy()


def solver(param, max_time):
    return initialize(param, max_time)
```

Compare the result with the supplied random `param.x0` using the same instance and budget.

```sh
.venv/bin/python -B -m experiments.pipelines.benchmark solvers/solver.py solvers/my_initializer.py --only A_1.npz B_1.npz --run short --output results/initialization.csv
```

In PowerShell, start the same command with `.\.venv\Scripts\python.exe`. The initializer's `objective` measures the quality of its starting positions, and `runtime_s` measures the time it spent computing them.

## Visualize a public instance

With the project environment, run these examples from the repository root and open the PNGs in `results/`.

```sh
.venv/bin/python -B -m visualization.visualize A_1.npz solvers/solver.py --run short --edges --output visualization-A_1.png
.venv/bin/python -B -m visualization.visualize C_1.npz solvers/solver.py --run long --edges --output visualization-C_1.png
```

In PowerShell, start the same commands with `.\.venv\Scripts\python.exe`.

Pass one public instance filename, followed by one or more solver `.py` files. For example, add `solvers/my_algorithm.py` after `solvers/solver.py` to see both results beside `x0`. Use `--run short` for 5 seconds (the default) or `--run long` for 20 seconds. Use `--edges` to add measured edges colored by absolute distance residual. All panels share axis limits, equal aspect ratios, and a single residual color scale when edges are shown.

The circles are sensors and the diamonds are anchors. The tool scores and plots each solver's projected result, and a failed trial shows its status. The course runner times the solver call. Plotting and saving happen afterward. Use a fresh PNG filename with `--output` or omit it to use the default instance-and-budget name, with `-edges` appended when requested.

## Record and animate an optimization trace

Give your solver file a `solve(param, max_time, *, record=None)` function and have the official `solver` call it without a callback. Use `python -B -m experiments.pipelines.record_trace INSTANCE SOLVER --run short` to run it separately for diagnostics. This command saves an NPZ and renders a standalone HTML viewer with the same filename stem. Use `--output` with a new `.npz` path to choose where both files go.

To record from Python, pass a recorder and save the trace after the algorithm returns. Here `param` is the course instance you loaded and `solve` is your own function.

```python
from experiments.pipelines.convergence_trace import Trace

trace = Trace("A_1.npz", "My diagnostic run")
solve(param, 20, record=trace)
trace.save("results/my-trace.npz")
```

Inside the algorithm, start a `time.perf_counter()` timer. At a selected iteration, call `record(x, iteration=k, elapsed_s=time.perf_counter() - started)` if `record` is present. Pass the full `(param.n, param.q)` position array. Aim for roughly 30 snapshots, including the initial and final positions once each. The recorder copies each selected array, so the algorithm can continue updating it in place. `Trace.load("results/my-trace.npz")` reads the arrays, iterations, time stamps, and label independently of the solver.

The artificial example below uses prescribed positions and synthetic timing. The second command reads the saved NPZ, projects and scores the snapshots with the course package, and writes a self-contained HTML viewer. It keeps the first and final snapshots and uses at most 32 frames. The right panel plots the objective as a percentage of the collapsed reference on a logarithmic Y-axis, with the raw objective and percentage in the title. The dashed reference line marks 100%. Use `--baseline LABEL OBJECTIVE` once per measured baseline to add labeled lines from raw objectives. The viewer uses a linear axis when any snapshot or plotted reference scores zero. If the collapsed reference itself is zero, the Y-axis shows raw objectives and the percentage is `n/a`.

```sh
.venv/bin/python -B -m examples.artificial_trace
.venv/bin/python -B -m visualization.render_trace results/artificial-trace.npz
```

Open `results/artificial-trace.html` directly in a modern browser. The file embeds the frames and controls and works offline. Use **Play/Pause**, **Previous/Next**, the left and right arrow keys, or the **Frame** slider. The **Speed** menu ranges from 0.25× to 4×. Playback holds the final frame for 1.5 seconds at normal speed before looping.

In PowerShell, start the same commands with `.\.venv\Scripts\python.exe`. For repeat runs, choose a fresh trace or viewer path with `--output`. An explicit `.gif` output path still exports a GIF.

### Compare trajectories and inspect lifting

Pass saved NPZs of the same instance to `visualization.render_trace` for an offline comparison. Each 2D panel shows its last recorded planar snapshot on the shared elapsed-time cursor. The objective plot uses course-projected planar scores. Play, pause, seek, or step between recorded samples. Elapsed time follows each recording and the viewer holds a position until another snapshot is available. It draws no interpolated layouts. Use `--interactive` to open this viewer for a single trace.

When a trace includes lifting samples, the viewer adds a rotatable 3D view with a stage selector. Fixed anchors stay at height zero. Bounded lifted trials and the `h/2` and `h/8` stages use the lifted distance loss computed with 3D edges. Their values appear in the lifted chart. Zero-height recovery candidates have a planar course objective, and the retained point is labeled after validation. The second attempt appears when it runs and a skipped attempt is labeled with its reason. The 2D comparison uses the main planar track throughout. Older saved traces load with their original times and a generic stage label.

Recording `Trace` directly enables stage labels and the auxiliary lifting track. Solver calls without a recorder use the standard path. Diagnostic sampling copies coordinates inside the time budget and can change how much work completes. Use official runs for timing or ranking. The same viewer accepts further planar traces and lifting tracks with different recovery stage labels.

After concurrent timing work is complete, capture all three actual solver paths at the same instance and budget. The long budget is the route that can execute the second lifting attempt.

```bash
source experiments/polish/lbfgsb_polish/environment.sh
out=results/optimization-visualizations
for solver in gnc_v5 gnc_v5_lbfgsb gnc_v5_lbfgsb_combined_lifting; do
  run_python -m experiments.pipelines.record_trace D_1.npz "solvers/$solver.py" --run long --record-only \
    --output "$out/$solver.npz"
done
run_python -m visualization.render_trace "$out/gnc_v5.npz" "$out/gnc_v5_lbfgsb.npz" \
  "$out/gnc_v5_lbfgsb_combined_lifting.npz" --output "$out/comparison.html"
run_python -m visualization.render_trace "$out/gnc_v5_lbfgsb_combined_lifting.npz" --interactive \
  --output "$out/combined-lift.html"
```

If the virtual environment is in another checkout, substitute `taskset -c "${POLISH_CPU:-2}" /path/to/.venv/bin/python -B` for `run_python` after sourcing the environment here.

To re-render the archived C_1 2D comparison without solving, use the original `gnc_v5-C_1-20s.npz` and the earlier `C_1-lifting-long.npz` as the two inputs. The archived 3D preview uses saved profile stage endpoints and approximate elapsed times summed from the recorded stage durations. Its `c1-profile-stages.npz` can be opened with the single-trace interactive command. These archives cover the earlier single lift. The published bundle includes the L-BFGS-B-only and combined comparisons and full second-attempt playback. [Viewer guide](viewers/README.md)

## Projected gradient descent experiment

`solvers/baselines/pgd.py` runs `run_pgd` from `solvers/optimizers/pgd.py`, starting at the supplied `x0`. For each measured edge $(i,j)$, let $r_{ij}=\lVert x_i-x_j\rVert_2-d_{ij}$. The objective is the mean of the official losses $\rho(r_{ij})$ over all $m$ edges. The derivative $\rho'(r)$ is $r$ for the squared loss and $\operatorname{clip}(r,-\delta,\delta)$ for Huber. For an edge of nonzero length, its contribution to the first endpoint is

$$
\frac{\rho'(r_{ij})}{m}\frac{x_i-x_j}{\lVert x_i-x_j\rVert_2}.
$$

Subtract the same contribution at the second endpoint. At coincident endpoints, the norm has no unique gradient direction, so the code uses zero for that edge's contribution. Anchor gradient entries are zero because anchors are fixed.

For each step size $\alpha$, form $y=P(x-\alpha g)$ with the official projection. Accept $y$ if $f(y)\le f(x)+10^{-4}\langle g,y-x\rangle$ and the computed objective strictly decreases. Halve $\alpha$ after a rejected trial. The first trial uses $0.1/\max_{i,k}|g_{ik}|$, which limits the largest coordinate move before projection to 0.1. Later trials start at twice the previous accepted step, capped by the same gradient-scaled limit. The solver checks a deadline at 95% of the supplied budget, including around trial evaluations, and returns the last accepted feasible iterate.

Run the short-budget comparison from the repository root.

```sh
.venv/bin/python -B -m experiments.pipelines.benchmark solvers/solver.py solvers/baselines/pgd.py --only A_1.npz B_1.npz C_1.npz D_1.npz --run short --output results/pgd-short.csv
```

Generate the static `x0` versus PGD plots and the interactive convergence viewers. After recording the start and first accepted step, the diagnostic recorder multiplies each sampled iteration number by 1.25 and rounds up to choose the next snapshot. It also records the final accepted iterate. Official benchmarks use `solver(param, max_time)` with recording disabled. Each plot or trace runs PGD separately, so its final objective can vary with the number of steps completed in time.

```sh
for instance in A_1 B_1 C_1 D_1; do
  .venv/bin/python -B -m visualization.visualize "${instance}.npz" solvers/baselines/pgd.py --run short --output "pgd-${instance}-comparison.png"
  .venv/bin/python -B -m experiments.pipelines.record_trace "${instance}.npz" solvers/baselines/pgd.py --run short
done
```

In PowerShell, run the benchmark command with `.\.venv\Scripts\python.exe` and use this loop for the plots and traces.

```powershell
foreach ($instance in 'A_1', 'B_1', 'C_1', 'D_1') {
    .\.venv\Scripts\python.exe -B -m visualization.visualize "${instance}.npz" solvers/baselines/pgd.py --run short --output "pgd-${instance}-comparison.png"
    .\.venv\Scripts\python.exe -B -m experiments.pipelines.record_trace "${instance}.npz" solvers/baselines/pgd.py --run short
}
```

Open the PNGs and HTML viewers in `results/`. Use `--output` with fresh filenames for repeat runs.

## Course baselines

The handout names two baselines. `solvers/baselines/mds_pgd.py` initializes with MDS-MAP (`solvers/initialization/mds.py`) using shortest-path distances, classical MDS, and a similarity fit to the anchors. It passes the projected start and the remaining budget to `run_pgd`. `solvers/baselines/levenberg_marquardt.py` runs `run_lm(param, max_time, *, x0=None, record=None)` from `solvers/optimizers/levenberg_marquardt.py`, which has the same calling convention as `run_pgd`. Each iteration solves the damped normal equations $(J^\top W J + \lambda\,\mathrm{diag}(J^\top W J))\,s = -J^\top W r$ over the free coordinates, where $W$ holds Huber IRLS weights (all ones for squared loss). It projects the trial point and accepts it only if the objective decreases.

Both baselines use an internal deadline at 90% of the requested time.

- MDS estimates shortest-path cost from the node and edge counts and embedding cost from the squared node count. It checks the combined estimate before starting and checks the embedding estimate again after shortest paths. If a stage cannot start or MDS finishes after the internal deadline, initialization returns the projected course `x0`. Time already spent still counts against PGD's budget. The solver returns the initialized point directly when less than 25 ms remains for PGD's first objective and gradient.
- LM starts with a trial reserve of at least 25 ms, scaled with the square of the free coordinate count. It raises the reserve to at least twice the slowest completed trial, including the damped system build, solve, projection, and scoring. It checks time before matrix work and again immediately before each sparse solve. A trial that overruns the internal deadline is discarded and LM returns the last accepted point.

The reserves are timing estimates based on public instance sizes. They may skip work that would have fit on a faster machine. SciPy calls already in progress run to completion, so machine load or an unexpectedly slow call can still cause a late return.

```sh
.venv/bin/python -B -m experiments.pipelines.benchmark solvers/solver.py solvers/baselines/mds_pgd.py solvers/baselines/levenberg_marquardt.py --run both --output results/baselines.csv
.venv/bin/python -B -m visualization.visualize C_1.npz solvers/baselines/mds_pgd.py solvers/baselines/levenberg_marquardt.py --run short --output baselines-C_1.png
.venv/bin/python -B -m experiments.pipelines.record_trace C_1.npz solvers/baselines/levenberg_marquardt.py --run short --output results/lm-C_1-short.npz
.venv/bin/python -B -m unittest discover -s tests -p test_baselines.py -v
```

In PowerShell, start the same commands with `.\.venv\Scripts\python.exe`. To build on a baseline, import `run_lm` from `optimizers.levenberg_marquardt` or an initializer from `initialization.baseline_initialization` in your own file in `solvers/`.

## Original GNC-v5

`solvers/final/gnc_pipeline.py` was developed outside this repository and ported here. Its tunable values are in `CONFIG` at the top of the file.

- **Start.** Squared-loss instances (no wrong distances) use MDS-MAP (`mds_start`). Huber instances use the rubber band plus spread (`initialization/rubber_band.py`). When `core.features.anchor_spread` is at most 0.1, meaning the anchors are collinear as in type B, they use hop-count MDS (`initialization/hop_mds.py`) instead.
- **Steps.**
  - On Huber instances only:
    - five LM iterations on the squared loss;
    - GNC with Geman–McClure weights and cutoff 2δ (`optimizers/gnc.py`), using at most 60% of the remaining time.
  - On all instances:
    - LM on the graded loss until it stalls;
    - Barzilai–Borwein projected gradient until the deadline.
- **Solves and deadline.** LM steps use preconditioned CG (`optimizers/weighted_lm.py`). Every step offers its points to one `core.budget.Budget` with an internal deadline at 85% of `max_time`, and the solver returns the best projected point offered.

`docs/values.json` holds values recorded with the course runner: the standalone versions of both baselines (`baseline_lm`, `baseline_pgd_mds`) and `gnc_v1`–`gnc_v5`. Reproduce and score `gnc_v5` against them, inspect one run, and run its tests:

```sh
.venv/bin/python -B -m experiments.pipelines.values solvers/final/gnc_pipeline.py --jobs 1 --compare docs/values.json --out results/gnc_v5-values.json
.venv/bin/python -B -m experiments.pipelines.inspect_run solvers/final/gnc_pipeline.py C_1 --time 5
.venv/bin/python -B -m experiments.pipelines.record_trace C_1.npz solvers/final/gnc_pipeline.py --run short --output results/gnc_v5-C_1-short.npz
.venv/bin/python -B -m unittest discover -s tests -p test_gnc_v5.py -v
```

Results against the team baselines, with layout plots for each instance type, are in [docs/gnc_v5-results.md](gnc_v5-results.md).

`experiments.pipelines.values` runs up to four trials at once by default (`--jobs`). Use `--jobs 1` for sequential runs. For comparable official measurements, follow the pinned, single-thread benchmark protocol. The `points` column applies the course rule (`course_package/common/points.py`) against the other solvers in the `--compare` file. `inspect_run` runs in-process, so its timing is not the official one.

## Compare saved traces with a collapsed reference

The collapsed reference places every free sensor at `(0.5, 0.5)` and preserves the supplied anchor positions. The diagnostic ratio is the current projected objective divided by the official objective of that reference. A ratio below 1 means the current objective is lower than the reference. A zero reference gives `n/a`.

Run the report below against the saved PGD traces. It compares the first and last snapshots with the collapsed reference and reports counts and mean official losses for free-to-free, free-to-anchor, and anchor-to-anchor edges at all three configurations. An empty group has a count of zero and a mean of `n/a`. These calculations run offline on saved traces.

```sh
.venv/bin/python -B -m experiments.pipelines.trace_diagnostics results/pgd-A_1-short.npz results/pgd-B_1-short.npz results/pgd-C_1-short.npz results/pgd-D_1-short.npz > results/pgd-short-diagnostics.md
```

Render viewers with the reference line from those same traces.

```sh
for instance in A_1 B_1 C_1 D_1; do
  .venv/bin/python -B -m visualization.render_trace "results/pgd-${instance}-short.npz" --output "results/pgd-${instance}-short-diagnostics.html"
done
```

In PowerShell, use `.\.venv\Scripts\python.exe` for the report. To save UTF-8 Markdown, pipe its output to `Set-Content -Encoding UTF8 results/pgd-short-diagnostics.md`. Use this loop for the viewers.

```powershell
foreach ($instance in 'A_1', 'B_1', 'C_1', 'D_1') {
    .\.venv\Scripts\python.exe -B -m visualization.render_trace "results/pgd-${instance}-short.npz" --output "results/pgd-${instance}-short-diagnostics.html"
}
```

## Measurement-graph report

The public instances contain no true positions, so solvers are judged only by the official objective against the two baselines. `experiments/pipelines/graph_report.py` adds truth-free context: connectivity, hops to the anchors, trilateration chains, and triangle-inequality violations of the measured distances. An edge is *flagged* when at least half of its triangles are violated. With `--solvers`, it runs each solver through the course runner and reports which edges each solution leaves as outliers and where pairs of solutions disagree. Findings for milestone 1 are in [docs/graph-analysis.md](graph-analysis.md).

```sh
.venv/bin/python -B -m experiments.pipelines.graph_report > results/graph-report.md
.venv/bin/python -B -m experiments.pipelines.graph_report --solvers solvers/baselines/mds_pgd.py solvers/baselines/levenberg_marquardt.py --run short > results/graph-report-short.md
.venv/bin/python -B -m unittest tests.test_graph -v
```

Use `--only A_1.npz D_1.npz` to restrict instances, `--tolerance 0.03` to ignore relative triangle violations up to 3%, and `--flag 0.75` to change the flagging threshold. In PowerShell, start the same commands with `.\.venv\Scripts\python.exe`. Solver files can import the analysis with `from graph.triangles import triangle_scores`.

## Outlier ensemble

`solvers/outliers/` scores every measured edge with several detectors and combines them into one score in [0, 1] (1 = likely wrong), a category (trusted, uncertain, suspect), and a weight for a weighted solve. How it works, how to add a detector, and the current findings are in [docs/outlier-ensemble.md](outlier-ensemble.md).

```sh
.venv/bin/python -B -m experiments.pipelines.outlier_report > results/outlier-report.md
.venv/bin/python -B -m experiments.pipelines.outlier_report --only B_1.npz D_1.npz --solver solvers/baselines/mds_pgd.py > results/outlier-report-mds.md
.venv/bin/python -B -m unittest tests.test_outliers -v
```

`--detectors` picks a subset, `--method max` takes the most suspicious vote instead of the weighted mean, and `--solver` supplies positions for the detectors that need them. In PowerShell, start the same commands with `.\.venv\Scripts\python.exe`.

## Trust-weighted recycling

`solvers/research/trust_recycle.py` turns the outlier-ensemble scores into edge weights, starts from MDS whose shortest paths route around suspect edges, alternates weighted LM with re-scoring (recycling, after AlphaFold 2), polishes with LM on the official objective, and returns the stage with the lowest official objective. `trusted_mds_lm.py` and `mds_lm.py` are ablations. Method, ablation, and benchmark results are in [docs/trust-recycle.md](trust-recycle.md).

```sh
.venv/bin/python -B -m experiments.pipelines.benchmark solvers/baselines/mds_pgd.py solvers/baselines/levenberg_marquardt.py solvers/research/mds_lm.py solvers/research/trusted_mds_lm.py solvers/research/trust_recycle.py --run both --output results/milestone2-benchmark.csv
.venv/bin/python -B -m unittest tests.test_trust_recycle -v
```

In PowerShell, start the same commands with `.\.venv\Scripts\python.exe`.

## Test and submit a pull request

With the pinned requirements installed, run the automated checks on Linux, macOS, or WSL.

```sh
.venv/bin/python -B -m unittest discover -s tests -v
```

In Windows PowerShell, run the following.

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

For the example algorithm branch above, commit and push your solver file.

```sh
git add -- solvers/my_algorithm.py
git commit -m "Add my localization solver"
git push -u origin experiments/my-algorithm
```

Open the pull request link printed by `git push`. If there is no link, open the repository on GitHub and choose **Pull requests** and then **New pull request**. Set the base branch to `feature/team-integration` and the compare branch to `experiments/my-algorithm`. Include the exact benchmark command, the results you observed, and any failed trials, then choose **Create pull request**. Ask another teammate to reproduce the checks and review the change. Merging requires explicit human approval. Reviewed releases reach `main` through a separate pull request. [Team workflow (archived)](archive/AGENTS.md)
