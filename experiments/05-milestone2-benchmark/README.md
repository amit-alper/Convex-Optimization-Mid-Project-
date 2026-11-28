# 05 Milestone 2 benchmark

**Question.** Run exactly as graded, do the new solvers beat both course baselines? And do their
layouts look like the region they should fill?

**Process.**
1. `pipelines.benchmark` with five solvers on all 12 public instances at 5 s and 20 s, through
   the course runner (separate process, one CPU thread). About 25 minutes.
2. Layouts: the two baselines and `trusted_mds_lm` on A_1-D_1 at 20 s, through the same course
   runner, positions projected as graded. About 4 minutes.

```sh
python -B experiments/05-milestone2-benchmark/run.py                    # both steps
python -B experiments/05-milestone2-benchmark/run.py --skip-benchmark   # step 2 only
python -B experiments/05-milestone2-benchmark/run.py --plot-only
```

**Outputs** in `results/05-milestone2-benchmark/`:

| File | Made by |
|---|---|
| `figures/process.png` | `experiments/flowcharts.py`: flow chart of this experiment's process |
| `tables/benchmark.csv` | step 1: one row per solver, instance, and budget (objective, runtime, status) |
| `tables/benchmark-terminal.txt` | step 1: the benchmark's terminal output |
| `tables/layout-<instance>-20s.npz` | step 2: saved positions and objectives |
| `figures/ratio-to-best-baseline.png` | step 1: objective / best baseline, all solvers, both budgets |
| `figures/layout-<instance>-20s.png` | step 2: positions per solver; red = edges with large residual |

**Result.**
- All 120 benchmark trials have status `ok`.
- `trusted_mds_lm` beats both baselines on every B-D instance at 20 s: B by 2.5-3.9%, C by
  4.4-7.4%, D by 0.1-1.1%. It ties on A. At 5 s it wins 7 of 9; C_1 is 39% worse.
- Layouts (shape only, no ground truth):
  - **B_1** (strip about 0.1 wide): LM's strip is the straightest but only about 0.04 wide, so it
    is squashed. Ours is about the right width but wavy, and has the lowest objective. A clean look
    is not a lower objective.
  - **C_1** (U around a hole): LM packs both arms into thin bands. In MDS + PGD the left arm is bent.
    Ours has the widest arms and the lowest objective, but no solver gives a clean U.
  - **D_1** (filled square): LM collapses into an hourglass, clearly wrong. The other two fill the
    square but leave empty patches, which are misplaced regions.

**Conclusion.** `trusted_mds_lm` is the best candidate. Its weak spot is C_1 at 5 s, where the
start lands in a bad basin. Details: `docs/trust-recycle.md`.
