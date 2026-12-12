# 03 Benchmark and layouts

**Question.** Run exactly as graded, do the new solvers beat both course baselines, do the layouts look like the region, and where are the remaining errors?

Parts: `benchmark.py`, `fold_strain.py`. Flow chart of every part: `results/starts/03-benchmark-and-layouts/figures/process.png` (made by `experiments/flowcharts.py`).

```sh
python -B experiments/starts/03-benchmark-and-layouts/run.py                  # all parts
python -B experiments/starts/03-benchmark-and-layouts/run.py --only benchmark
python -B experiments/starts/03-benchmark-and-layouts/run.py --plot-only      # redraw from results/starts/03-benchmark-and-layouts/tables/
```

## Milestone 2 benchmark (`benchmark.py`)

**Question.** Run exactly as graded, do the new solvers beat both course baselines? And do their
layouts look like the region they should fill?

**Process.**
1. `experiments.pipelines.benchmark` with five solvers on all 12 public instances at 5 s and 20 s, through
   the course runner (separate process, one CPU thread). About 25 minutes.
2. Layouts: the two baselines and `trusted_mds_lm` on A_1-D_1 at 20 s, through the same course
   runner, positions projected as graded. About 4 minutes.

```sh
python -B experiments/starts/03-benchmark-and-layouts/run.py --only benchmark                    # both steps
python -B experiments/starts/03-benchmark-and-layouts/run.py --only benchmark --skip-benchmark   # step 2 only
python -B experiments/starts/03-benchmark-and-layouts/run.py --only benchmark --plot-only
```

**Outputs** in `results/starts/03-benchmark-and-layouts/`:

| File | Made by |
|---|---|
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

**Part conclusion.** `trusted_mds_lm` is the best candidate. Its weak spot is C_1 at 5 s, where the
start lands in a bad basin. Details: `docs/trust-recycle.md`.

## Fold strain (`fold_strain.py`)

**Question.** At `trusted_mds_lm`'s final points, many edges the ensemble trusts still have
|r| > delta. Are these errors regional (folded or crumpled regions) or scattered?

**Why it matters.** Regional errors need a regional move, such as re-embedding or reflecting a
whole region. Scattered errors do not.

**Process.** `solvers/research/trusted_mds_lm.py` through the course runner at 20 s on B_1, C_1, D_1.
Trusted edges are those with ensemble score < 0.3 (graph detectors). With 3% noise, nearly all
correct edges should fit within delta. A node's *strain* is the share of its trusted edges with
|r| > delta.

```sh
python -B experiments/starts/03-benchmark-and-layouts/run.py --only fold_strain              # about 1.5 minutes
python -B experiments/starts/03-benchmark-and-layouts/run.py --only fold_strain --plot-only
```

**Outputs** in `results/starts/03-benchmark-and-layouts/`:

| File | Made by |
|---|---|
| `tables/strain.csv` | objective, trusted edges, unfit trusted edges, mean strain per instance |
| `tables/trusted_mds_lm-<instance>-20s.npy` | the solver's positions |
| `figures/strain-<instance>-20s.png` | positions shaded by strain; red = unfit trusted edges |

**Result.**

| Instance | Unfit trusted edges | Nodes with strain > 0.5 |
|---|---|---|
| B_1 | 1,774 of 7,254 (24%) | 9% |
| C_1 | 3,227 of 10,769 (30%) | 15% |
| D_1 | 1,692 of 5,365 (32%) | 14% |

- **C_1:** the strain concentrates in both arms of the U and in the left half of the bottom, with
  dense red seams. These regions are crumpled or folded.
- **B_1:** the strain sits in clusters along the strip (around x = 0.1-0.15, 0.6-0.8, and
  0.9), where the strip also bends.
- **D_1:** the strain is spread evenly, with no regional pattern.

**Part conclusion.** C and B have regional errors that a local method cannot leave. A regional repair
(re-embed a strained region from its trusted edges, attach it to its surroundings with a reflection
allowed, keep the move only if the official objective drops) targets them. Expect little gain on D.

## Conclusion

trusted_mds_lm is the best solver: it never loses to the best baseline at 20 s. Its weak spot is C_1 at 5 s, where its start lands in a bad basin. The remaining errors are regional on C and B (folded or crumpled regions) and scattered on D, so a regional repair or a multi-start targets C and B.
