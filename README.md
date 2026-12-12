# Sensor-network localization

**Optimization 67731 · Mid-semester project · Topic 4**

Given a sparse graph of noisy distance measurements and a few anchors with known positions, where should the remaining sensors lie? We estimate their coordinates in the unit square by minimizing the mean loss of the measured distance residuals while keeping the anchors fixed. The public instances use squared loss for family A and Huber loss for families B–D, where some distances are corrupted. [Problem and scoring](course_package/README.md)

[Algorithm overview](docs/ALGORITHM_OVERVIEW.md) · [Benchmark results](docs/benchmarks/final-4944b15/REPORT.md) · [Interactive viewers](docs/viewers/README.md) · [Experiments](experiments/README.md) · [Team research index](docs/research/team-integration.md) · [Development guide](docs/DEVELOPMENT.md)

## Submitted solver

The submission entry point is [`solver.py`](solver.py) in the repository root. It adds `solvers/` to the import path and exposes `solver(param, max_time)` from [`solvers/final/combined_solver.py`](solvers/final/combined_solver.py).

1. **Construct a planar layout.** Squared-loss instances use multidimensional scaling on graph shortest-path distances (MDS-MAP). On Huber instances, nearly collinear anchors lead to hop-count multidimensional scaling. Other anchor geometries use a harmonic embedding followed by a spreading step.
2. **Fit the measured distances.** On Huber instances, graduated non-convexity progressively downweights large residuals during the search. Weighted Levenberg–Marquardt and box-constrained L-BFGS-B then polish the layout against the official loss.
3. **Escape a planar local minimum.** On Huber instances, a verified direction of negative curvature can lift the free sensors into 3D while the anchors stay fixed. The solver optimizes there, reduces the height bound to one half and one eighth of the observed peak, then returns to the plane. It keeps the best feasible planar result. The 5-second route reserves time for a short lift. The 20-second route can attempt a second lift if enough time remains.

**Only this solver is submitted.** The other files in `solvers/` (course baselines, the original GNC-v5, trust-based solvers, ablations and templates) and everything in `experiments/` are controls and experiments. They are kept to reproduce our studies and are not part of the submitted algorithm. [Algorithm overview](docs/ALGORITHM_OVERVIEW.md)

![Five recorded C_1 layouts showing the planar start, 3D lift, two height reductions and retained planar result](docs/figures/c1-lifting-recovery.png)

*One C_1 recovery, recorded during a 20-second diagnostic run. Color encodes sensor height. The [offline viewers](docs/viewers/README.md) let you rotate the lifted layout and follow its return to the plane.*

## Results

The final public benchmark ran the submitted solver and four controls (MDS-MAP + PGD, LM from `x0`, original GNC-v5, GNC-v5 + L-BFGS-B) on all 12 public instances at 5 and 20 seconds. The results are stored as CSV tables:

| Table | Contents |
| --- | --- |
| [per-instance.csv](docs/benchmarks/final-4944b15/per-instance.csv) | objective, wall time and peak memory for every solver, instance and budget |
| [pairwise-by-budget.csv](docs/benchmarks/final-4944b15/pairwise-by-budget.csv) | wins, ties, losses and relative improvement against each control, per budget |
| [pairwise-by-family.csv](docs/benchmarks/final-4944b15/pairwise-by-family.csv) | the same comparison per instance family (A–D) |
| [resources-by-budget.csv](docs/benchmarks/final-4944b15/resources-by-budget.csv) | wall time and peak memory summaries per solver and budget |

Plots: [objective improvement](docs/benchmarks/final-4944b15/plots/objective-improvement.png) · [win/tie/loss outcomes](docs/benchmarks/final-4944b15/plots/course-outcomes.png) · [time and memory](docs/benchmarks/final-4944b15/plots/runtime-memory.png). Protocol and reproduction: [benchmark report](docs/benchmarks/final-4944b15/REPORT.md).

![Per-instance reductions in official objective relative to the four controls at both budgets](docs/benchmarks/final-4944b15/plots/objective-improvement.png)

## Quick start

Install Python 3.12 and the dependencies, then run the submitted solver on all 12 public instances at both budgets with the supplied course runner.

```sh
git clone https://github.com/amit-alper/Convex-Optimization-Mid-Project-.git
cd Convex-Optimization-Mid-Project-
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -B course_package/test_solver.py solver.py --run both
```

In Windows PowerShell, use `python -m venv .venv` and `.\.venv\Scripts\python.exe` in place of `.venv/bin/python`. Expect 24 rows with status `ok`. `--run short` uses 5 seconds and `--run long` 20 seconds. As in grading, the submission also runs from inside the course package: copy `solver.py`, `solvers/` and `requirements.txt` next to `test_solver.py` and run `python test_solver.py solver.py`.

## Repository layout

```
solver.py           submission entry point (imports solvers/final/combined_solver.py)
solvers/final/      the submitted solver (combined_solver.py) and the stages it is built from
solvers/baselines/  course baselines (MDS-MAP + PGD, Levenberg–Marquardt) and plain PGD
solvers/research/   research solvers and ablations (not part of the submitted algorithm)
solvers/*/          shared packages: core, initialization, optimizers, graph, outliers, refinement
evaluation/         time, memory and objective-against-time runs of the submitted solver vs the baselines (cluster script + plots)
visualization/      static figures and offline trace viewers
experiments/        numbered studies and component experiments (not part of the submitted algorithm);
                    experiments/pipelines/ holds the benchmark, trace and report tools, and build_submission.py builds the course zip
results/            tracked outputs of the numbered experiments
docs/               algorithm overview, benchmark archives, research notes, development guide
docs/archive/       internal workflow and integration notes kept for reference
tests/              unittest suite
course_package/     supplied course runner and public instances (not included in the submission zip)
```

## Contributors

- **Amit Alper** implemented the MDS-MAP + PGD and Levenberg–Marquardt course baselines, organized the solver packages, and developed the graph, outlier-detection and trust studies on the shared research branch. [Graph and refinement studies](experiments/README.md)
- **Adi Yefroimsky** developed GNC-v5, including geometry-dependent initialization, weighted LM, robust continuation and the original planar polish. [GNC-v5 results](docs/gnc_v5-results.md)
- **Liam Lorenz** developed the shared benchmarking and visualization tools, L-BFGS-B polishing, and the curvature-guided lifting and recovery stages, and archived the combined solver evaluation. [Component experiments](docs/benchmarks/final-4944b15/references/INDEX.md)
