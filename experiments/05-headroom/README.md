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
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/05-headroom/run.py   # about 25 minutes
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/05-headroom/run.py --only breadth --instances B_2 C_2 D_2
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/05-headroom/run.py --only depth --instances C_1 --budget 120
python -B experiments/05-headroom/run.py --plot-only
```

Run breadth before depth: `breadth+depth` reads `breadth-best-<instance>.npy`.

## Result

Full run on 2026-12-05 (Windows, Intel Core 5 320, one BLAS thread). It took about 25 minutes,
not 70, because every depth arm stalled long before 300 s.

**Headroom** (`tables/headroom.md`; reviewed 20 s = the breadth call "reviewed, seed 0"):

| Instance | Reviewed 20 s | Best breadth (20 s calls) | Depth | Breadth+depth | Headroom |
|---|---|---|---|---|---|
| B_1 | 3.6070e-06 | 3.5706e-06 | 3.6064e-06 | 3.5694e-06 | 1.04% |
| C_1 | 1.2672e-05 | 1.2630e-05 | 1.2595e-05 | 1.2630e-05 | 0.61% |
| D_1 | 4.2825e-05 | 4.2611e-05 | 4.2661e-05 | 4.2607e-05 | 0.51% (0.13%, see below) |

D_1 correction: the "reviewed, seed 0" call ran slowly in this run (17.0 s, as did the next one).
Two reruns on a quiet machine both returned 4.2661e-05 in 6.2 s, which equals the depth arm. Against
that value, D_1's headroom is **0.13%**.

**Breadth** (`figures/breadth.png`, gain over 5 seeds vs the reviewed seed-0 call; median, best):

| Variant | B_1 | C_1 | D_1 |
|---|---|---|---|
| reviewed (other seeds) | −0.72%, +0.00% | −0.03%, +0.07% | +0.07%, +0.30% |
| trusted_warmup | **−0.13%, +1.01%** | **+0.13%, +0.33%** | **+0.32%, +0.50%** |
| trust_start | −0.59%, −0.00% | −0.08%, +0.18% | +0.25%, +0.40% |
| huber_warmup | −0.25%, +0.19% | −0.09%, +0.15% | +0.27%, +0.31% |

On B, seed 0 is the luckiest of the 5 reviewed seeds (they span −1.84% to 0%). So a negative median
on B does not mean worse than the reviewed solver on average. Compare variant medians with the reviewed median instead.
D calls normally return in 6–7 s of the 20 s budget (18 of 20 calls). B returns in 11–17 s, and C
uses its full 17 s.

**Depth** (`tables/depth-attempts.csv`): lifts from the same point stall fast. The 20 s and 40 s
caps never rescued a failed 10 s lift.

| Instance | Improving lifts, then stall | Where the last improvement happened |
|---|---|---|
| B_1 | 2 | 19 s (the reviewed 20 s solver already does 2) |
| C_1 | 4 | 30 s (the reviewed 20 s solver gets 1–2: the second is "insufficient-time" in 4 of 5 calls) |
| D_1 | 2 | 6 s (inside the reviewed run) |

Breadth+depth adds at most 0.03% over the best breadth point: breadth's winners are already lift-stalled.

## Conclusion

1. **The headroom is small.** With unlimited time and 23 extra runs per instance, the best values are
   1.0% (B_1), 0.6% (C_1) and 0.1% (D_1) below today's 20 s result. These are best-of-many values, so
   the reachable gain for one run is lower. Large gains will not come from more time on these
   instances; consistency matters as much as the mean.
2. **The source differs by family:**
   - **B: breadth.** Lifting stalls after 2 lifts, but the start decides the basin (the reviewed
     seeds alone span 1.8%). The trusted warm-up has the best median and the best single result.
   - **C: depth.** More lifts keep paying until about 30 s, and the 20 s solver usually runs out of
     time before its second lift. A faster pipeline (JAX, sparse LU) turns directly into objective here.
   - **D: nothing left.** It finishes in 6 s and is within 0.13% of the best found.
3. **The trusted warm-up has the best median gain of the four variants on all three families.** This
   contradicts the earlier "C and D neutral" reading (2 repeats, in-process), so confirm it on the `_2`
   and `_3` instances before switching it on for C and D.
4. **D leaves about 13 s of its 20 s budget unused.** A second start (another seed or the trusted
   warm-up) fits in the budget at no risk, and the solver would keep the better result. This is the cheapest in-budget ensemble.

Limits: one instance per family; depth is one run per arm; differences under about 0.5% between
single runs are noise (see Setup). Next: breadth on `B_2 C_2 D_2 B_3 C_3 D_3` to confirm points 2–4.
