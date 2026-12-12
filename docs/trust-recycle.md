# Trust-weighted recycling (milestone 2)

Branch `refinemnt_and_graph_sturtcure`. Baseline files are unchanged.

## Method

`solvers/research/trust_recycle.py`:

1. **Edge weights.** Score every edge with the graph detectors (`triangle_violation`,
   `triangle_blame`, `beyond_range`; docs/outlier-ensemble.md) and map the combined score s to
   w = 0.05 + 0.95 (1 - s)^2.
2. **Trusted MDS start** (`initialization/trusted_mds.py`). Shortest paths use lengths d / w,
   so a suspect short edge no longer makes a false shortcut. Then classical MDS and an anchor fit,
   both taken from the baseline.
3. **Recycling** (`refinement/recycle.py`, after AlphaFold 2). Three cycles of weighted LM
   (`optimizers/edge_weighted_lm.py` on `core/weighted.py`), re-scoring the edges after each cycle with
   the residual detector added. The cycles use 60% of the remaining time.
4. **Polish.** LM on the official objective for the rest of the 0.9 max_time budget.
5. **Return** the stage with the lowest official objective.

Ablations:
- `trusted_mds_lm.py`: steps 1, 2, 4, 5 (no weighted cycles).
- `mds_lm.py`: the baseline MDS start, then step 4 (no trust anywhere).

All three use the same LM code and timing as each other.

## Reproduce

```sh
.venv/bin/python -B -m experiments.pipelines.benchmark solvers/baselines/mds_pgd.py solvers/baselines/levenberg_marquardt.py solvers/research/mds_lm.py solvers/research/trusted_mds_lm.py solvers/research/trust_recycle.py --run both --output results/milestone2-benchmark.csv
.venv/bin/python -B -m unittest tests.test_trust_recycle -v
```

The benchmark takes about 25 minutes. Every trial finished on time with status `ok` (slowest
short run 4.48 s, slowest long run 17.97 s).

## Results (course runner, single thread, official objective, lower is better)

Ratio = objective / best of the two baselines (`mds_pgd`, `levenberg_marquardt`) on the same
instance and budget. Below 1 beats both baselines.

| Instance | Budget | Best baseline | mds_lm | trusted_mds_lm | trust_recycle |
|---|---|---|---|---|---|
| A_1-A_3 | both | MDS+PGD | 1.000 | 1.000 | 1.006-1.013 |
| B_1 | 5 s | 3.895e-6 | 0.985 | **0.954** | 0.959 |
| B_2 | 5 s | 4.177e-6 | 1.010 | 0.963 | **0.957** |
| B_3 | 5 s | 3.435e-6 | 0.992 | 0.974 | **0.972** |
| C_1 | 5 s | 1.496e-5 | **0.945** | 1.391 | 1.168 |
| C_2 | 5 s | 1.703e-5 | 0.938 | 0.909 | **0.899** |
| C_3 | 5 s | 1.758e-5 | 0.986 | **0.936** | 0.991 |
| D_1 | 5 s | 4.387e-5 | 0.997 | **0.988** | 0.991 |
| D_2 | 5 s | 3.752e-5 | 1.003 | **0.997** | 1.002 |
| D_3 | 5 s | 3.354e-5 | 1.067 | 1.002 | 1.025 |
| B_1 | 20 s | 3.862e-6 | 0.992 | **0.961** | 0.967 |
| B_2 | 20 s | 4.134e-6 | 1.018 | **0.973** | 1.012 |
| B_3 | 20 s | 3.413e-6 | 0.995 | 0.975 | **0.972** |
| C_1 | 20 s | 1.422e-5 | 0.963 | **0.942** | 0.950 |
| C_2 | 20 s | 1.650e-5 | 0.944 | 0.926 | **0.907** |
| C_3 | 20 s | 1.601e-5 | 0.981 | **0.956** | **0.956** |
| D_1 | 20 s | 4.382e-5 | 0.996 | **0.989** | 0.992 |
| D_2 | 20 s | 3.747e-5 | 1.004 | **0.998** | 1.000 |
| D_3 | 20 s | 3.349e-5 | 1.005 | **0.999** | 1.017 |

Raw numbers are in `results/milestone2-benchmark.csv` (Git ignores `results/`).

## What the numbers say

- **`trusted_mds_lm` is the best candidate so far.** It beats both baselines on every B-D
  instance at 20 s, by 0.1-1.1% on D, 2.5-3.9% on B, and 4.4-7.4% on C, and ties on A. At 5 s it
  wins 7 of 9 B-D instances. The exceptions are C_1, which is 39% worse because the trusted start
  lands in a bad basin and 5 s is not enough to leave it, and D_3, which is 0.2% worse.
- **The trusted start is what helps.** `trusted_mds_lm` beats `mds_lm` (same LM, baseline MDS
  start) on 17 of 18 B-D runs. The exception is C_1 at 5 s.
- **Weighted recycling does not help consistently.** `trust_recycle` beats `trusted_mds_lm` on 6
  of 18 B-D runs, ties on 1, and loses on 11. On A it ends about 1% worse, because the weighted cycles move
  it to a slightly different local minimum.
- **Changing the weights changes little.** At 5 s on B_1-D_1, floors of 0.05, 0.01, and 0.001
  and powers of 1, 2, and 4 move B and D by < 0.1%. C moves by up to 25% but with no consistent
  direction, which looks like run-to-run variation in which basin LM lands in.

## Why recycling is weak here

Huber loss already caps the pull of a wrong edge at delta, so down-weighting it barely changes
the local landscape. At the final points, 23-42% of the edges the ensemble trusts (score < 0.3)
still have |r| > delta on B_1-D_1. Correct edges with 3% noise should almost all be within delta,
so whole regions sit in wrong basins (folds, mirror images). Local re-weighting cannot undo a
fold; the start or a global move must. That points to milestone 3: several starts ranked by
the official objective, and local repair of regions where trusted edges disagree with the
solution.

## Defaults and knobs

`refinement/recycle.py`: `CYCLES = 3`, `CYCLE_SHARE = 0.6`, `WEIGHT_FLOOR = 0.05`,
`WEIGHT_POWER = 2.0`. `trust_recycle.solve(..., cycles=0)` is `trusted_mds_lm`. Detector weights
live in `solvers/outliers/registry.py`.
