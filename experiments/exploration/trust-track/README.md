# Trust track: detect wrong distances, start from trusted MDS

Our first solver line, `solvers/trusted_mds_lm.py`: flag suspect distances, build a trusted MDS start, then LM on the official objective. It was later replaced by GNC (`solvers/gnc_v5_lbfgsb_combined_lifting.py`, the final solver), so every result here is about `trusted_mds_lm` and its variants, **not the final solver**. The final solver's benchmark against the baselines is `docs/benchmarks/final-4944b15/REPORT.md`.

Each section below was a separate experiment; its number is kept so older notes still map.

| Section | Parts |
|---|---|
| 01: Graph structure and outliers | `graph_structure`, `outlier_ensemble` |
| 03: Benchmark of the trust-track solvers and their layouts | `trusted_mds_benchmark`, `fold_strain` |
| 02: Refinement ablations | `weight_sweep`, `recycling`, `edge_pruning` |
| 04: Type A optimality | `a_optimality` |

```sh
python -B experiments/exploration/trust-track/run.py                  # all parts
python -B experiments/exploration/trust-track/run.py --only PART      # one part
python -B experiments/exploration/trust-track/run.py --plot-only      # redraw from results/exploration/trust-track/tables/
```

## 01: Graph structure and outliers

**Question.** Without ground truth, what do the measured distances say about wrong edges and connectivity, and can several outlier detectors find the wrong edges?

Parts: `graph_structure.py`, `outlier_ensemble.py`.

```sh
python -B experiments/exploration/trust-track/run.py --only graph_structure outlier_ensemble                  # all parts
python -B experiments/exploration/trust-track/run.py --only graph_structure
python -B experiments/exploration/trust-track/run.py --only graph_structure outlier_ensemble --plot-only      # redraw from results/exploration/trust-track/tables/
```

### Graph structure and baseline fit (`graph_structure.py`)

**Question.** Without ground truth, what do the measured distances say about wrong edges and
connectivity, and how well do the two baselines fit?

**Process.**
1. `pipelines.graph_report` on all 12 public instances. It uses the measured distances only; no
   solver runs. An edge is *flagged* when at least half of its triangles violate the triangle
   inequality.
2. The same report with both baselines run through the course runner at 5 s, to compare their
   residuals with the flags.
3. Trilateration chains grown from the best seed triangle (a node joins once it has 3 placed
   neighbors), over all edges and over the edges left after removing the flagged ones.

```sh
python -B experiments/exploration/trust-track/run.py --only graph_structure              # about 3 minutes
python -B experiments/exploration/trust-track/run.py --only graph_structure --plot-only
```

**Outputs** in `results/exploration/trust-track/`:

| File | Made by |
|---|---|
| `tables/graph-properties.csv` | steps 1 and 3: flagged share, violated triangles, hops, chain coverage per instance |
| `tables/graph-report.md` | step 1: the full report |
| `tables/graph-report-baselines-5s.md` | step 2: report with both baselines at 5 s |
| `figures/flagged-vs-stated.png` | step 1: flagged share against the handout's wrong-distance rate |
| `figures/trilateration-coverage.png` | step 3: chain coverage with and without flagged edges |

**Result.**
- Flagged edges: 29-31% on B and C, 41-44% on D, 0-1.6% on A. The handout states 30%, 30%, 40%,
  and 0% wrong distances.
- Every graph is connected; nodes are up to 10-16 hops from the nearest anchor on B-D.
- Removing the flagged edges collapses trilateration coverage: to 3-20% on D and 21-95% on B and
  C, from 82-100% with all edges.
- Both baselines leave 45-57% of B-D edges with |r| > delta, against 30-40% wrong distances, and
  their positions differ by more than a median edge length on 81-98% of the nodes.

**Part conclusion.** Triangle flags are a usable outlier signal. Suspect edges should be down-weighted,
not removed. The baselines sit in wrong basins, which leaves room to beat them.

### Outlier ensemble (`outlier_ensemble.py`)

**Question.** Do several outlier detectors together catch more wrong edges than the triangle test
alone?

**Process.** `score_edges` with the three graph detectors (`triangle_violation`, `triangle_blame`,
`beyond_range`) on all 12 public instances; no solver runs. Edges longer than the estimated
radio range R are almost surely wrong, because correct distances cannot exceed it. The share of
those edges each detector scores >= 0.5 is a recall check that needs no ground truth.

```sh
python -B experiments/exploration/trust-track/run.py --only outlier_ensemble              # a few seconds
python -B experiments/exploration/trust-track/run.py --only outlier_ensemble --plot-only
```

**Outputs** in `results/exploration/trust-track/`:

| File | Made by |
|---|---|
| `tables/detectors.csv` | R, too-long share, category shares, and each detector's recall per instance |
| `tables/outlier-report.md` | `pipelines.outlier_report`: the full per-detector report |
| `figures/edge-lengths.png` | histograms of measured lengths on A_1-D_1, colored by the ensemble's category, with R dashed |
| `figures/too-long-recall.png` | recall on too-long edges per detector, B-D |

**Result.**
- The histograms show the mechanism: correct lengths rise up to R and stop; on B-D a flat band
  of suspect edges runs from R to 2R, plus a pile of suspect edges at very short lengths. A has
  no edges past R.
- Too-long edges are 16-18% of B/C and 21-22% of D, about half the stated error rates, as
  expected if wrong distances spread evenly over [0, 2R].
- Recall on too-long edges: triangle_violation 61-70%, triangle_blame 46-63%, ensemble 79-90%.

**Part conclusion.** The ensemble beats each triangle detector on every B-D instance. The triangle
test alone misses about a third of the clearly wrong edges.

### Conclusion

Triangle flags track the stated wrong-distance rate, and the ensemble catches more of the clearly wrong edges than any single detector. Suspect edges should be down-weighted, not removed, because removing them breaks trilateration. The baselines sit in wrong basins, which leaves room to beat them.

## 03: Benchmark of the trust-track solvers and their layouts

**Question.** Run exactly as graded, do the trust-track solvers (`trusted_mds_lm`, `trust_recycle`) beat both course baselines, do their layouts look like the region, and where are the remaining errors? This is not the final solver; its benchmark is `docs/benchmarks/final-4944b15/REPORT.md`.

Parts: `trusted_mds_benchmark.py`, `fold_strain.py`.

```sh
python -B experiments/exploration/trust-track/run.py --only trusted_mds_benchmark fold_strain                  # all parts
python -B experiments/exploration/trust-track/run.py --only trusted_mds_benchmark
python -B experiments/exploration/trust-track/run.py --only trusted_mds_benchmark fold_strain --plot-only      # redraw from results/exploration/trust-track/tables/
```

### Trust-track benchmark (`trusted_mds_benchmark.py`)

**Question.** Run exactly as graded, do the trust-track solvers beat both course baselines? And do their
layouts look like the region they should fill?

**Process.**
1. `pipelines.benchmark` with five solvers on all 12 public instances at 5 s and 20 s, through
   the course runner (separate process, one CPU thread). About 25 minutes.
2. Layouts: the two baselines and `trusted_mds_lm` on A_1-D_1 at 20 s, through the same course
   runner, positions projected as graded. About 4 minutes.

```sh
python -B experiments/exploration/trust-track/run.py --only trusted_mds_benchmark                    # both steps
python -B experiments/exploration/trust-track/run.py --only trusted_mds_benchmark --skip-benchmark   # step 2 only
python -B experiments/exploration/trust-track/run.py --only trusted_mds_benchmark --plot-only
```

**Outputs** in `results/exploration/trust-track/`:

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

### Fold strain (`fold_strain.py`)

**Question.** At `trusted_mds_lm`'s final points, many edges the ensemble trusts still have
|r| > delta. Are these errors regional (folded or crumpled regions) or scattered?

**Why it matters.** Regional errors need a regional move, such as re-embedding or reflecting a
whole region. Scattered errors do not.

**Process.** `solvers/trusted_mds_lm.py` through the course runner at 20 s on B_1, C_1, D_1.
Trusted edges are those with ensemble score < 0.3 (graph detectors). With 3% noise, nearly all
correct edges should fit within delta. A node's *strain* is the share of its trusted edges with
|r| > delta.

```sh
python -B experiments/exploration/trust-track/run.py --only fold_strain              # about 1.5 minutes
python -B experiments/exploration/trust-track/run.py --only fold_strain --plot-only
```

**Outputs** in `results/exploration/trust-track/`:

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

### Conclusion

trusted_mds_lm is the best solver: it never loses to the best baseline at 20 s. Its weak spot is C_1 at 5 s, where its start lands in a bad basin. The remaining errors are regional on C and B (folded or crumpled regions) and scattered on D, so a regional repair or a multi-start targets C and B.

## 02: Refinement ablations

**Question.** Once we have edge scores, does using them during the optimization (weights, recycling, pruning) improve on the starting point?

Parts: `weight_sweep.py`, `recycling.py`, `edge_pruning.py`.

```sh
python -B experiments/exploration/trust-track/run.py --only weight_sweep recycling edge_pruning                  # all parts
python -B experiments/exploration/trust-track/run.py --only weight_sweep
python -B experiments/exploration/trust-track/run.py --only weight_sweep recycling edge_pruning --plot-only      # redraw from results/exploration/trust-track/tables/
```

### Weight sweep (`weight_sweep.py`)

**Question.** In `trust_recycle`, do the weight floor, the weight power, or the number of
recycling cycles change the result?

**Process.** `solvers/trust_recycle.py` run in-process at 5 s on B_1, C_1, D_1, once per setting.
Edge weight w = floor + (1 - floor)(1 - score)^power. Objectives are divided by the best course
baseline at 5 s (from the benchmark part of experiment 03).

```sh
python -B experiments/exploration/trust-track/run.py --only weight_sweep   # about 1.5 minutes
python -B experiments/exploration/trust-track/run.py --only weight_sweep --plot-only
```

**Outputs** in `results/exploration/trust-track/`:

| File | Made by |
|---|---|
| `tables/weight-sweep.csv` | one row per setting and instance: the official objective |
| `figures/weight-sweep.png` | objective / best baseline per setting |

**Result.** B_1 and D_1 change by less than 0.2% across all six settings. C_1 ranges from 1.38e-5
(6 cycles) to 1.77e-5, with no consistent pattern; the same setting gave different C_1 values in
earlier runs.

**Part conclusion.** The weight shape barely matters. C's spread is run-to-run variation in which basin
LM lands in, not an effect of the weights (see 04).

### Recycling ablation (`recycling.py`)

**Question.** Where does trust_recycle's gain come from: the trusted MDS start, or the weighted
recycling cycles?

**Process.** Four pipelines in-process at 5 s on all B-D instances. Each returns its best stage by
the official objective:

| Label | Pipeline | Solver file |
|---|---|---|
| (a) | baseline MDS, then LM | `mds_lm.py` |
| (b) | trusted MDS, then LM | `trusted_mds_lm.py` |
| (c) | trusted MDS, then 3 weighted LM cycles, then LM | `trust_recycle.py` |
| (d) | random x0, then 3 weighted LM cycles, then LM | (in the script) |

Objectives are divided by the best course baseline at 5 s (from the benchmark part of experiment 03).

```sh
python -B experiments/exploration/trust-track/run.py --only recycling   # about 3 minutes
python -B experiments/exploration/trust-track/run.py --only recycling --plot-only
```

**Outputs** in `results/exploration/trust-track/`:

| File | Made by |
|---|---|
| `tables/components.csv` | one row per instance and pipeline: the official objective |
| `figures/components.png` | objective / best baseline for (a)-(d) |

**Result.**
- (b) beats (a) on 8 of 9 instances. The exception is C_1, where the trusted start is 39% worse
  than the best baseline.
- (c) against (b): better on 3, worse on 6, with small differences.
- (d) is worst on 8 of 9 (on C_1 it is second best).

**Part conclusion.** The trusted start is the gain. Weighted recycling does not help, because Huber
already caps a wrong edge's pull at delta. The start decides the outcome.

### Edge pruning (`edge_pruning.py`)

**Question.** Without the trusted MDS start, does refinement during the optimization help when it
removes suspect edges (hard removal, not down-weighting)?

**Process.** In-process at 5 s on all B-D instances. Two starts: the course x0 and the baseline
MDS, whose own time counts in the budget. Three pipelines from each start, each returning its
best stage by the official objective:

| Pipeline | Steps |
|---|---|
| plain LM (control) | LM on the official objective |
| prune once | score edges (graph detectors), remove those with score >= 0.7 (each sensor keeps its 3 least suspect edges), LM on the kept edges, then the official polish |
| prune + refine | as above, but 3 rounds: after each round re-score with the residuals at x and prune again (edges can come back), then the official polish |

The pruning loop is `solvers/refinement/prune.py`. Objectives are divided by the best course
baseline at 5 s (from the benchmark part of experiment 03).

```sh
python -B experiments/exploration/trust-track/run.py --only edge_pruning   # about 5 minutes
python -B experiments/exploration/trust-track/run.py --only edge_pruning --plot-only
```

**Outputs** in `results/exploration/trust-track/`:

| File | Made by |
|---|---|
| `tables/pruning.csv` | one row per instance, start, and pipeline: objective and share of edges removed |
| `figures/pruning.png` | objective / best baseline, one panel per start |

**Result.** Pruning removes 15-16% of the edges on B and C, 19-20% on D (fewer than the 30-40%
wrong distances: the triangle detectors miss some, and the guard restores some).

Mean ratio to the best baseline over the 9 instances:

| Start | Plain LM | Prune once | Prune + refine |
|---|---|---|---|
| course x0 | 1.099 | 1.075 | 1.091 |
| baseline MDS | 1.100 | 1.093 | 1.197 |

- **From x0:** pruning once beats plain LM on 7 of 9 instances (ties C_3, loses B_3), by about
  2% on average. It still loses to the best baseline everywhere except C_1.
- **From MDS:** pruning once is neutral (within 1%, except D_3 at -6%).
- **Prune + refine is unstable:** from MDS it gives the best result on C_3 (0.92) and the worst on
  C_1 (2.18). Re-scoring with residuals trusts what fits the current positions; in a wrong basin
  that removes correct edges and locks the error in.
- For comparison, the trusted MDS start alone (`trusted_mds_lm`) beats both baselines on 7 of 9
  at 5 s (the benchmark part of experiment 03).

**Part conclusion.** Hard removal behaves like down-weighting with a floor near 0 (the weight_sweep part above): a
small help from a bad start, no help from a good one. Refinement that re-scores from the current
positions is risky, because residuals are only a good outlier signal once the positions are
right. What matters most is still the start.

### Conclusion

The trusted MDS start is the gain. Weighting, recycling, and pruning during the optimization change the result by a few percent at most: the Huber loss already caps a wrong edge's pull, and the official polish pulls the solution back. Re-scoring from the current positions is risky, because residuals are a good outlier signal only once the positions are right. The open question is the ceiling: how much a perfect detector would gain (synthetic data, next).

## 04: Type A optimality

**Question.** Can our type A results still improve, or are they already the best attainable?

**Setup.** Type A uses the squared loss (as the handout says, and as each A instance file
specifies): 64 sensors, 4 anchors, 1% noise, no wrong distances.

**Process**, per A instance:
1. Ours: `solvers/trusted_mds_lm.py` at 5 s (in-process).
2. 300 random starts in the box, each followed by LM (`optimizers/edge_weighted_lm.py` with no weights,
   so the official objective) for 0.3 s.
3. A noise reference that needs no ground truth: 0.5 * mean((0.01 d)^2) * (m - 2 * free) / m. This
   is the expected objective of a least-squares fit when every distance carries 1% noise (m edges,
   2 coordinates per free sensor).

```sh
python -B experiments/exploration/trust-track/run.py --only a_optimality   # about 3 minutes
python -B experiments/exploration/trust-track/run.py --only a_optimality --plot-only
```

**Outputs** in `results/exploration/trust-track/`:

| File | Made by |
|---|---|
| `tables/summary.csv` | ours, best of the random starts, share reaching ours, noise reference, gradient at ours |
| `tables/random-starts.csv` | the final objective of every random start |
| `figures/random-restarts.png` | histogram of random-start finals, with ours and the noise reference marked |

**Result.**

| Instance | Ours | Best of 300 random starts | Random starts reaching ours | Noise reference |
|---|---|---|---|---|
| A_1 | 9.7158e-7 | 9.7158e-7 | 1% | 1.21e-6 |
| A_2 | 1.2541e-6 | 1.2541e-6 | 1% | 1.29e-6 |
| A_3 | 1.2549e-6 | 1.2549e-6 | 6% | 1.36e-6 |

Our points are stationary (largest gradient entry 1e-13 or below). Most random starts end 100 to
500 times higher.

**Conclusion.** On A we already reach the best objective found by 300 restarts, and it sits at the
level the 1% noise allows. There is no objective left to gain on A. What matters is reaching it
every time: random starts almost never do, the MDS start always does, and the weighted recycling
cycles cost about 1% (benchmark part of experiment 03). A solver should skip the weighted cycles when the ensemble
flags almost nothing, as on A.
