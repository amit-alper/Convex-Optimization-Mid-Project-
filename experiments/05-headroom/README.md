# 05 Headroom: what can more time buy?

**Question.** Without the 20 s limit, how much lower can the objective go on B, C and D? And
does the gain come from **depth** (one run that keeps lifting) or **breadth** (several starts and
warm-ups, keeping the best)? The answer says where to spend effort under the real limit:
- the depth curve keeps falling: more lifts pay, so speed-ups (JAX, sparse LU) turn directly into objective;
- breadth beats depth at equal compute: an ensemble pays once it fits in 20 s;
- both flatten near today's value: these instances are close to what we can reach; work on consistency instead.

**Setup.** Branch `experiments/headroom-extended-time`, started from `origin/feature/team-integration`
at `5c7c86e`. Nothing graded changes. Every arm wraps the reviewed combined solver
(`solvers/gnc_v5_lbfgsb_combined_lifting.py`) through its `wrap_recipe` / `lift_finish` hooks
(`headroom_arms.py`). Runs are in-process with one BLAS thread. Development instances are B_1, C_1
and D_1. The `_2` and `_3` instances come afterwards, to confirm.

**Run-to-run noise.** Stage and lift caps are wall-clock deadlines, so the same arm can land in a
different basin on a repeat. In the smoke test (B_1, 40 s), two identical depth runs ended at
3.6032e-6 and 3.6000e-6, and breadth+depth at 3.5874e-6 and 3.6117e-6. Treat differences below
about 0.5% between single runs as noise. The seeds in breadth give a spread, not one sample.

There is no ground truth, so success means a lower **official objective** than the reviewed solver
at 20 s (the "reviewed, seed 0" breadth call). Gain = % lower than that value.

## Part breadth: variants and seeds at the normal 20 s

**Process.** 4 variants × 5 seeds, each one call of the reviewed solver at `max_time = 20`:

| Variant | Changes |
|---|---|
| `reviewed` | nothing (seed 0 is the reviewed solver exactly) |
| `trusted_warmup` | squared warm-up weighted by graph trust (`refinement/steps.trusted_warmup`) |
| `trust_start` | trust-aware start: masked hop-count MDS (collinear anchors) or a trust-weighted rubber band |
| `huber_warmup` | warm-up on the official Huber weights instead of the squared loss |

The seed changes the random choices inside the start (hop-MDS landmarks, spread pair sampling).

**Outputs** in `results/05-headroom/`:

| File | Made by |
|---|---|
| `tables/breadth.csv` | one row per call: objective, seconds, lift statuses |
| `tables/breadth-best-<instance>.npy` | the best point over all calls (the start of breadth+depth) |
| `figures/breadth.png` | gain of every call against the reviewed 20 s result, per variant |

## Part depth: lifting until it stalls

**Process.** Two arms per instance, each with a 300 s budget (the solver returns by 0.85 of it):
- `depth`: the reviewed pipeline, then repeated lifts from the best point. A lift's cap starts at the
  reviewed 10 s and grows to 20 s and then 40 s after each failure, because a deterministic lift from
  the same point with the same cap repeats itself. An improvement resets the cap. The run stops when
  3 lifts in a row fail.
- `breadth+depth`: the same lifts, started from breadth's best point.

**Outputs** in `results/05-headroom/`:

| File | Made by |
|---|---|
| `tables/depth-summary.csv` | per arm: final objective, time, lifts, improving lifts, stop reason |
| `tables/depth-attempts.csv` | per lift: cap, status, best after it, time |
| `tables/depth-curves.csv` | best objective against seconds |
| `tables/headroom.md`, `headroom.csv` | reviewed 20 s, best of each arm, headroom |
| `figures/depth.png` | gain against total compute (log scale) for breadth, depth and breadth+depth |

## Reproduce

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/05-headroom/run.py   # about 70 minutes
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/05-headroom/run.py --only breadth --instances B_2 C_2 D_2
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/05-headroom/run.py --only depth --instances C_1 --budget 120
python -B experiments/05-headroom/run.py --plot-only
```

Run breadth before depth: `breadth+depth` reads `breadth-best-<instance>.npy`.

## Result

Pending the full run.

## Conclusion

Pending.
