# 04 Recycling ablation

**Question.** Where does trust_recycle's gain come from: the trusted MDS start, or the weighted
recycling cycles?

**Process.** Four pipelines in-process at 5 s on all B-D instances. Each returns its best stage by
the official objective:

| Label | Pipeline | Solver file |
|---|---|---|
| `figures/process.png` | `experiments/flowcharts.py`: flow chart of this experiment's process |
| (a) | baseline MDS, then LM | `mds_lm.py` |
| (b) | trusted MDS, then LM | `trusted_mds_lm.py` |
| (c) | trusted MDS, then 3 weighted LM cycles, then LM | `trust_recycle.py` |
| (d) | random x0, then 3 weighted LM cycles, then LM | (in the script) |

Objectives are divided by the best course baseline at 5 s (from experiment 05).

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/04-recycling-ablation/run.py   # about 3 minutes
python -B experiments/04-recycling-ablation/run.py --plot-only
```

**Outputs** in `results/04-recycling-ablation/`:

| File | Made by |
|---|---|
| `tables/components.csv` | one row per instance and pipeline: the official objective |
| `figures/components.png` | objective / best baseline for (a)-(d) |

**Result.**
- (b) beats (a) on 8 of 9 instances. The exception is C_1, where the trusted start is 39% worse
  than the best baseline.
- (c) against (b): better on 3, worse on 6, with small differences.
- (d) is worst on 8 of 9 (on C_1 it is second best).

**Conclusion.** The trusted start is the gain. Weighted recycling does not help, because Huber
already caps a wrong edge's pull at delta. The start decides the outcome.
