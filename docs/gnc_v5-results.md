# gnc_v5 against the team baselines

Official course-runner objectives (`common/runner.py`: separate process, one thread, seed 0) on the 12 public
instances. Lower is better. Measured on 2026-11-28 on one Linux machine (12 cores) with Python 3.14,
numpy 2.5.5 and scipy 1.18.1. The baselines ran one trial at a time (`experiments.pipelines.benchmark`); gnc_v5 ran twice,
4 trials at a time (`experiments.pipelines.values`). The percentages compare gnc_v5's first run with each baseline.

| Instance | Budget | MDS + PGD | LM | gnc_v5 (run 1 / run 2) | vs MDS + PGD | vs LM |
|---|---|---:|---:|---:|---:|---:|
| A_1 | 5 s | 9.7158e-07 | 2.2797e-04 | 9.7158e-07 / 9.7158e-07 | -0.0% | -99.6% |
| A_1 | 20 s | 9.7158e-07 | 2.2797e-04 | 9.7158e-07 / 9.7158e-07 | -0.0% | -99.6% |
| A_2 | 5 s | 1.2541e-06 | 2.3211e-04 | 1.2541e-06 / 1.2541e-06 | -0.0% | -99.5% |
| A_2 | 20 s | 1.2541e-06 | 2.3211e-04 | 1.2541e-06 / 1.2541e-06 | -0.0% | -99.5% |
| A_3 | 5 s | 1.2549e-06 | 4.6294e-04 | 1.2549e-06 / 1.2549e-06 | -0.0% | -99.7% |
| A_3 | 20 s | 1.2549e-06 | 4.6294e-04 | 1.2549e-06 / 1.2549e-06 | -0.0% | -99.7% |
| B_1 | 5 s | 3.8984e-06 | 4.5479e-06 | 3.7352e-06 / 3.7345e-06 | -4.2% | -17.9% |
| B_1 | 20 s | 3.8625e-06 | 4.0976e-06 | 3.7345e-06 / 3.7345e-06 | -3.3% | -8.9% |
| B_2 | 5 s | 4.1895e-06 | 4.5829e-06 | 3.9866e-06 / 3.9879e-06 | -4.8% | -13.0% |
| B_2 | 20 s | 4.1358e-06 | 4.4488e-06 | 3.9865e-06 / 3.9865e-06 | -3.6% | -10.4% |
| B_3 | 5 s | 3.4374e-06 | 3.6388e-06 | 3.3319e-06 / 3.3323e-06 | -3.1% | -8.4% |
| B_3 | 20 s | 3.4165e-06 | 3.5707e-06 | 3.3318e-06 / 3.3318e-06 | -2.5% | -6.7% |
| C_1 | 5 s | 1.5492e-05 | 1.4976e-05 | 1.2799e-05 / 1.2796e-05 | -17.4% | -14.5% |
| C_1 | 20 s | 1.4510e-05 | 1.4220e-05 | 1.2796e-05 / 1.2796e-05 | -11.8% | -10.0% |
| C_2 | 5 s | 1.9870e-05 | 1.7040e-05 | 1.4328e-05 / 1.4328e-05 | -27.9% | -15.9% |
| C_2 | 20 s | 1.7491e-05 | 1.6496e-05 | 1.4328e-05 / 1.4328e-05 | -18.1% | -13.1% |
| C_3 | 5 s | 1.8578e-05 | 1.7505e-05 | 1.4150e-05 / 1.4147e-05 | -23.8% | -19.2% |
| C_3 | 20 s | 1.6994e-05 | 1.6022e-05 | 1.4120e-05 / 1.4121e-05 | -16.9% | -11.9% |
| D_1 | 5 s | 4.3890e-05 | 4.7518e-05 | 4.3128e-05 / 4.3125e-05 | -1.7% | -9.2% |
| D_1 | 20 s | 4.3816e-05 | 4.6251e-05 | 4.3125e-05 / 4.3125e-05 | -1.6% | -6.8% |
| D_2 | 5 s | 3.7541e-05 | 4.0922e-05 | 3.6939e-05 / 3.6939e-05 | -1.6% | -9.7% |
| D_2 | 20 s | 3.7470e-05 | 3.9394e-05 | 3.6939e-05 / 3.6939e-05 | -1.4% | -6.2% |
| D_3 | 5 s | 3.3546e-05 | 3.7580e-05 | 3.2804e-05 / 3.2786e-05 | -2.2% | -12.7% |
| D_3 | 20 s | 3.3490e-05 | 3.6375e-05 | 3.2780e-05 / 3.2780e-05 | -2.1% | -9.9% |

- On every B, C and D instance, at both budgets, gnc_v5 has a lower objective than both baselines. On A it reaches the same minimum as
  MDS + PGD, which counts as a tie under the course points rule (values within 0.01%, `common/points.py`).
  Against the two baselines, gnc_v5 gets 100 points on all 24 instance-budget pairs in both runs.
- Every trial returned in time. gnc_v5's slowest trials took 4.26 s (5 s budget) and 17.02 s (20 s budget).
- `docs/values.json` holds the values recorded for the standalone versions (`baseline_*`, `gnc_v1`-`gnc_v5`). The
  ported gnc_v5 reproduces its `gnc_v5` values within run-to-run noise.

## Layouts at 20 s

Each figure shows the random start `x0`, MDS + PGD, LM and gnc_v5, with the edges colored by absolute distance residual
(`visualization/visualize.py --edges`). Each plot re-runs the solvers, so the objectives in the titles can differ
slightly from the table. The figures were reduced to a 256-color palette to keep the repository small.

### A_1

![A_1, 20 s: x0, MDS + PGD, LM, gnc_v5](figures/gnc_v5-vs-baselines-A_1-long.png)

gnc_v5 and MDS + PGD reach the same layout. LM from the random `x0` stays tangled.

### B_1

![B_1, 20 s: x0, MDS + PGD, LM, gnc_v5](figures/gnc_v5-vs-baselines-B_1-long.png)

All three keep the 10:1 strip along the collinear anchors. MDS + PGD bends it in the middle, LM leaves gaps between groups of sensors, and gnc_v5 keeps it even.

### C_1

![C_1, 20 s: x0, MDS + PGD, LM, gnc_v5](figures/gnc_v5-vs-baselines-C_1-long.png)

The largest difference. gnc_v5 recovers the full U around the hole, with the corner anchors covered. MDS + PGD squashes the U (shortest paths run around the hole), and LM produces thin arms.

### D_1

![D_1, 20 s: x0, MDS + PGD, LM, gnc_v5](figures/gnc_v5-vs-baselines-D_1-long.png)

MDS + PGD is close to gnc_v5. LM pinches the square into an X.

## Reproduce

```sh
.venv/bin/python -B -m experiments.pipelines.benchmark solvers/baselines/mds_pgd.py solvers/baselines/levenberg_marquardt.py --run both --output results/baselines.csv
.venv/bin/python -B -m experiments.pipelines.values solvers/final/gnc_pipeline.py --compare docs/values.json --out results/gnc_v5-values.json
.venv/bin/python -B -m visualization.visualize C_1.npz solvers/baselines/mds_pgd.py solvers/baselines/levenberg_marquardt.py solvers/final/gnc_pipeline.py --run long --edges --output C_1-long-comparison.png
.venv/bin/python -B -m experiments.pipelines.record_trace C_1.npz solvers/final/gnc_pipeline.py --run long --output results/gnc_v5-C_1-long.npz
```

Repeat the last two commands for other instances and for `--run short`. The trace command also writes the interactive
HTML viewer (`results/gnc_v5-C_1-long.html`).
