# 04 Type A optimality

**Question.** Can our type A results still improve, or are they already the best attainable?

**Setup.** Type A uses the squared loss (as the handout says, and as each A instance file
specifies): 64 sensors, 4 anchors, 1% noise, no wrong distances.

**Process**, per A instance:
1. Ours: `solvers/research/trusted_mds_lm.py` at 5 s (in-process).
2. 300 random starts in the box, each followed by LM (`optimizers/edge_weighted_lm.py` with no weights,
   so the official objective) for 0.3 s.
3. A noise reference that needs no ground truth: 0.5 * mean((0.01 d)^2) * (m - 2 * free) / m. This
   is the expected objective of a least-squares fit when every distance carries 1% noise (m edges,
   2 coordinates per free sensor).

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/validation/04-a-optimality/run.py   # about 3 minutes
python -B experiments/validation/04-a-optimality/run.py --plot-only
```

**Outputs** in `results/validation/04-a-optimality/`:

| File | Made by |
|---|---|
| `figures/process.png` | `experiments/flowcharts.py`: flow chart of the process |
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
