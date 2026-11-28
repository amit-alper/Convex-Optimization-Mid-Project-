# 03 Weight sweep

**Question.** In `trust_recycle`, do the weight floor, the weight power, or the number of
recycling cycles change the result?

**Process.** `solvers/trust_recycle.py` run in-process at 5 s on B_1, C_1, D_1, once per setting.
Edge weight w = floor + (1 - floor)(1 - score)^power. Objectives are divided by the best course
baseline at 5 s (from experiment 05).

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/03-weight-sweep/run.py   # about 1.5 minutes
python -B experiments/03-weight-sweep/run.py --plot-only
```

**Outputs** in `results/03-weight-sweep/`:

| File | Made by |
|---|---|
| `figures/process.png` | `experiments/flowcharts.py`: flow chart of this experiment's process |
| `tables/weight-sweep.csv` | one row per setting and instance: the official objective |
| `figures/weight-sweep.png` | objective / best baseline per setting |

**Result.** B_1 and D_1 change by less than 0.2% across all six settings. C_1 ranges from 1.38e-5
(6 cycles) to 1.77e-5, with no consistent pattern; the same setting gave different C_1 values in
earlier runs.

**Conclusion.** The weight shape barely matters. C's spread is run-to-run variation in which basin
LM lands in, not an effect of the weights (see 04).
