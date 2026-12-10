# Experiments

Every experiment we ran, what it asked, what it found, and the command that reproduces it.
The final solver is `solvers/gnc_v5_lbfgsb_combined_lifting.py`; the course baselines are
`solvers/mds_pgd.py` (MDS + projected gradient) and `solvers/levenberg_marquardt.py` (LM from x0).

The experiments are in two groups:

- **[Exploration](#exploration-ways-to-improve-the-solver)** (`exploration/`): ideas we tried to make
  the solver better, and other solvers we built on the way. Most ended in "no"; the final solver
  keeps only what passed.
- **[Validation](#validation-how-good-is-the-final-solver)** (`validation/`): how good the final
  solver is, how far it is from the best reachable value, and how it behaves on networks like the
  hidden ones.

Run from the repository root. Each `run.py` runs every part of its experiment; `--only PART` runs
some, and `--plot-only` redraws the figures from the saved tables without rerunning anything:

```sh
python -B experiments/<group>/<name>/run.py                 # recompute and redraw every part
python -B experiments/<group>/<name>/run.py --only PART     # some parts
python -B experiments/<group>/<name>/run.py --plot-only     # redraw from results/<group>/<name>/tables/
```

Times are on one CPU thread. ⏱ marks timing-sensitive experiments: the result depends on
wall-clock deadlines, so run them on a quiet machine (no IDE, browser or other jobs), for example
`python -B experiments/exploration/speed/run.py > speed.log 2>&1`. On Windows PowerShell, use
`.\.venv\Scripts\python.exe` in place of `python`.

The "was" column gives the experiment's earlier number, used in older notes and commit messages.

## Exploration: ways to improve the solver

| Experiment | Was | Question | Answer | Parts | Time | Key figure |
|---|---|---|---|---|---|---|
| [trust-track](exploration/trust-track/README.md) | 01 | What do the distances say about wrong edges, and can detectors find them? | Triangle flags track the wrong-distance rate; the ensemble beats any single detector | graph_structure, outlier_ensemble | 3 min | [flagged-vs-stated](../results/exploration/trust-track/figures/flagged-vs-stated.png) |
| | 03 | As graded, do the trust-track solvers (`trusted_mds_lm`, our first line, before GNC) beat both baselines? | `trusted_mds_lm` never loses at 20 s; errors are regional on B and C | trusted_mds_benchmark, fold_strain | 32 min | [ratio-to-best-baseline](../results/exploration/trust-track/figures/ratio-to-best-baseline.png) |
| | 02 | Do weights, recycling, or pruning during the optimization help `trusted_mds_lm`? | Only a few percent; the trusted start is the gain | weight_sweep, recycling, edge_pruning | 10 min | [components](../results/exploration/trust-track/figures/components.png) |
| | 04 | Can `trusted_mds_lm` still improve on type A? | No: it already reaches the best of 300 restarts | a_optimality | 3 min | [random-restarts](../results/exploration/trust-track/figures/random-restarts.png) |
| [better-starts](exploration/better-starts/README.md) | 08 | Can a different start close the B and C gaps found in validation/synthetic-data? | No: no start passes the decision rules fixed before the run. Patch starts (MDS-MAP(P), ASAP) are the untested lead | start_scan, landmark_scan | 35 min ⏱ | [start-scan](../results/exploration/better-starts/figures/start-scan.png) |
| | 09 | Does keeping the better of the final solver's start and trusted MDS (after warm-up) beat the final solver as graded? | No: fails the decision rules on B, C and D (pooled −0.07% / +0.02% / −0.02% at 20 s); the lower warmed objective does not predict the final result, and at 5 s the second start never fits | choice, course | 40 min ⏱ | [course](../results/exploration/better-starts/figures/course.png) |
| [speed](exploration/speed/README.md) | 06 | Would an N× faster 5 s solver (sparse reuse, LU, JAX) score better? | No: 5 s already matches 20 s, and even ×4 gains nothing beyond noise | speedup, speedup20, course | 90 min ⏱ | [speedup](../results/exploration/speed/figures/speedup.png) |

**Solver-development studies.** These built the final solver's polish and lifting stages. Each
folder's README has its own commands; the folders have not been moved into `exploration/` yet.

| Study | What it decided |
|---|---|
| [L-BFGS-B polishing](lbfgsb_polish/README.md) | Box-constrained L-BFGS-B as the final planar polish |
| [Fused edge evaluation](fused_edge_evaluation/README.md) | One pass computes lengths, residuals and loss in the planar polish; used by the 5 s route |
| [Dimension lifting](dimension_lifting/README.md), [height continuation](lifting_continuation/README.md), [lifting integration](lifting_integration/README.md) | Escaping planar local minima by lifting to 3D and returning to the plane |
| [Short lifting](short_lifting/README.md), [repeated lifting](repeated_lifting/README.md), [combined lifting and viewers](combined_lifting/README.md) | The 5 s and 20 s lifting routes in the final solver |
| [Trust initializer pilot](team_integration/README.md) | A trust-weighted start in the final solver: failed the regression criterion, disabled |

## Validation: how good is the final solver?

| Experiment | Was | Question | Answer | Parts | Time | Key figure |
|---|---|---|---|---|---|---|
| [Final benchmark](../docs/benchmarks/final-4944b15/REPORT.md) | | As graded, how does the final solver compare with both baselines on the 12 public instances at 5 s and 20 s? | Median 5.2% / 4.6% lower objective than MDS + PGD and 21.9% / 15.0% lower than LM, at 5 s / 20 s | (archived run) | | [objective-improvement](../docs/benchmarks/final-4944b15/plots/objective-improvement.png) |
| [headroom](validation/headroom/README.md) | 05 | With unlimited time, how much lower can B, C and D go, and from depth or breadth? | Little: 1.3–1.7% on B (from the start; trusted warm-up wins on all 3), ≤0.4% on C and D | breadth, depth | 25 min | [breadth](../results/validation/headroom/figures/breadth.png) |
| [synthetic-data](validation/synthetic-data/README.md) | 07 | Can we generate networks like the hidden ones, with true positions, and how does the solver do on them? | Yes: disk graph, wrong distances uniform on [0, 2R], δ = R/16; twins are as hard as the public instances (within 4%). Safe up to 5,000 nodes; B and C end 1–3% above the truth's local minimum because of the start; D is a data failure | measurement_model, fingerprint, objective_level, generate, scaling, stages, slow_machine, accuracy | 60 min ⏱ | [scaling](../results/validation/synthetic-data/figures/scaling.png), [accuracy](../results/validation/synthetic-data/figures/accuracy.png) |
| [Time and memory profile](optimization_performance/README.md) | | Wall time and peak memory of the final solver at 5 s and 20 s, and where the time goes by stage | See the study (folder not moved yet) | | | |

## Layout

```
experiments/<group>/<name>/          group: exploration or validation
    README.md      question; per part: process, outputs (which process made each file), result;
                   then the conclusion (merged experiments keep one section each)
    run.py         runs every part
    <part>.py      one part: measures, writes tables, draws figures
    probe.py       (some) runs the solver once in a fresh process, called by the parts
results/<group>/<name>/
    tables/        numbers: CSV and Markdown (plus saved positions .npy/.npz for redrawing)
    figures/       PNG; each title names the experiment, and its subtitle names the process and budget
```

`experiments/common.py` holds what the scripts share: one CPU thread as in grading, solver names and
colors (a solver keeps its color in every figure), the course-runner call, the comparison with the
best baseline, and the plot helpers.

## How to read the results

- **There is no ground truth** on the public instances. The only score is the official objective,
  compared with the two course baselines on the same instance and budget. "Ratio" means objective
  divided by the lower of the two baseline objectives, so below 1 beats both baselines. The
  synthetic instances in `validation/synthetic-data` do have true positions.
- **Layout figures check shape, not score.** B should look like a straight strip about 0.1 wide,
  C like a U around a hole, D like a filled square.
- **Two ways a solver is run.** *Course runner*: a separate process with one CPU thread, exactly as
  graded (`pipelines.benchmark`, `run_in_course_runner`). *In-process*: called directly from the
  script, which is faster for sweeps. Repeated runs differ slightly, because the solver completes a
  different number of iterations in the time.
