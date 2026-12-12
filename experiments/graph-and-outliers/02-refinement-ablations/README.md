# 02 Refinement ablations

**Question.** Once we have edge scores, does using them during the optimization (weights, recycling, pruning) improve on the starting point?

Parts: `weight_sweep.py`, `recycling.py`, `edge_pruning.py`. Flow chart of every part: `results/graph-and-outliers/02-refinement-ablations/figures/process.png` (made by `experiments/flowcharts.py`).

```sh
python -B experiments/graph-and-outliers/02-refinement-ablations/run.py                  # all parts
python -B experiments/graph-and-outliers/02-refinement-ablations/run.py --only weight_sweep
python -B experiments/graph-and-outliers/02-refinement-ablations/run.py --plot-only      # redraw from results/graph-and-outliers/02-refinement-ablations/tables/
```

## Weight sweep (`weight_sweep.py`)

**Question.** In `trust_recycle`, do the weight floor, the weight power, or the number of
recycling cycles change the result?

**Process.** `solvers/research/trust_recycle.py` run in-process at 5 s on B_1, C_1, D_1, once per setting.
Edge weight w = floor + (1 - floor)(1 - score)^power. Objectives are divided by the best course
baseline at 5 s (from the benchmark part of experiment 03).

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/graph-and-outliers/02-refinement-ablations/run.py --only weight_sweep   # about 1.5 minutes
python -B experiments/graph-and-outliers/02-refinement-ablations/run.py --only weight_sweep --plot-only
```

**Outputs** in `results/graph-and-outliers/02-refinement-ablations/`:

| File | Made by |
|---|---|
| `tables/weight-sweep.csv` | one row per setting and instance: the official objective |
| `figures/weight-sweep.png` | objective / best baseline per setting |

**Result.** B_1 and D_1 change by less than 0.2% across all six settings. C_1 ranges from 1.38e-5
(6 cycles) to 1.77e-5, with no consistent pattern; the same setting gave different C_1 values in
earlier runs.

**Part conclusion.** The weight shape barely matters. C's spread is run-to-run variation in which basin
LM lands in, not an effect of the weights (see 04).

## Recycling ablation (`recycling.py`)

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
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/graph-and-outliers/02-refinement-ablations/run.py --only recycling   # about 3 minutes
python -B experiments/graph-and-outliers/02-refinement-ablations/run.py --only recycling --plot-only
```

**Outputs** in `results/graph-and-outliers/02-refinement-ablations/`:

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

## Edge pruning (`edge_pruning.py`)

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
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/graph-and-outliers/02-refinement-ablations/run.py --only edge_pruning   # about 5 minutes
python -B experiments/graph-and-outliers/02-refinement-ablations/run.py --only edge_pruning --plot-only
```

**Outputs** in `results/graph-and-outliers/02-refinement-ablations/`:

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

## Conclusion

The trusted MDS start is the gain. Weighting, recycling, and pruning during the optimization change the result by a few percent at most: the Huber loss already caps a wrong edge's pull, and the official polish pulls the solution back. Re-scoring from the current positions is risky, because residuals are a good outlier signal only once the positions are right. The open question is the ceiling: how much a perfect detector would gain (synthetic data, next).
