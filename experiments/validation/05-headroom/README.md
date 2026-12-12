# 05 Headroom: what can more time buy?

**Question.** Without the 20 s limit, how much lower can the objective go on B, C and D? And
does the gain come from **depth** (one run that keeps lifting) or **breadth** (several starts and
warm-ups, keeping the best)? The answer says where to spend effort under the real limit:
- the depth curve keeps falling: more lifts pay, so speed-ups (JAX, sparse LU) turn directly into objective;
- breadth beats depth at equal compute: an ensemble pays once it fits in 20 s;
- both flatten near today's value: these instances are close to what we can reach; work on consistency instead.

**Setup.** Branch `experiments/headroom-extended-time`, started from `origin/feature/team-integration`
at `5c7c86e`. Nothing graded changes. Every arm wraps the reviewed combined solver
(`solvers/final/combined_solver.py`) through its `wrap_recipe` / `lift_finish` hooks
(`headroom_arms.py`). Runs are in-process with one BLAS thread. Breadth ran on all 9
Huber instances (B, C, D × `_1` to `_3`). Depth ran on the development instances B_1, C_1 and D_1.

**Run-to-run noise.** Stage and lift caps are wall-clock deadlines, so the same arm can land in a
different basin on a repeat. In the smoke test (B_1, 40 s), two identical depth runs ended at
3.6032e-6 and 3.6000e-6, and breadth+depth at 3.5874e-6 and 3.6117e-6. Treat differences below
about 0.5% between single runs as noise. The seeds in breadth give a spread, not one sample.

There is no ground truth, so success means a lower **official objective** than the reviewed solver
at 20 s. Gain = % lower than the reference. In breadth, the reference is the **median of the reviewed
solver's 5 seeds**, because one seed alone can be lucky or unlucky (the reviewed seeds span up to 2.8% on B).
The depth tables use the single "reviewed, seed 0" call, as the generated `headroom.md` does.

## Part breadth: variants and seeds at the normal 20 s

**Process.** 4 variants × 5 seeds, each one call of the reviewed solver at `max_time = 20`:

| Variant | Changes |
|---|---|
| `reviewed` | nothing (seed 0 is the reviewed solver exactly) |
| `trusted_warmup` | squared warm-up weighted by graph trust (`refinement/steps.trusted_warmup`) |
| `trust_start` | trust-aware start: masked hop-count MDS (collinear anchors) or a trust-weighted rubber band |
| `huber_warmup` | warm-up on the official Huber weights instead of the squared loss |

The seed changes the random choices inside the start (hop-MDS landmarks, spread pair sampling).

**Outputs** in `results/validation/05-headroom/`:

| File | Made by |
|---|---|
| `tables/breadth.csv` | one row per call: objective, seconds, lift statuses |
| `tables/breadth-best-<instance>.npy` | the best point over all calls (the start of breadth+depth) |
| `tables/breadth-summary.csv` | per instance and variant: median, best and worst gain over seeds, median seconds |
| `figures/breadth.png` | gain of every call against the reviewed median, per variant (rows B, C, D) |

## Part depth: lifting until it stalls

**Process.** Two arms per instance, each with a 300 s budget (the solver returns by 0.85 of it):
- `depth`: the reviewed pipeline, then repeated lifts from the best point. A lift's cap starts at the
  reviewed 10 s and grows to 20 s and then 40 s after each failure, because a deterministic lift from
  the same point with the same cap repeats itself. An improvement resets the cap. The run stops when
  3 lifts in a row fail.
- `breadth+depth`: the same lifts, started from breadth's best point.

**Outputs** in `results/validation/05-headroom/`:

| File | Made by |
|---|---|
| `tables/depth-summary.csv` | per arm: final objective, time, lifts, improving lifts, stop reason |
| `tables/depth-attempts.csv` | per lift: cap, status, best after it, time |
| `tables/depth-curves.csv` | best objective against seconds |
| `tables/headroom.md`, `headroom.csv` | reviewed 20 s, best of each arm, headroom |
| `figures/depth.png` | gain against total compute (log scale) for breadth, depth and breadth+depth |

## Reproduce

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/validation/05-headroom/run.py   # about 25 minutes
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/validation/05-headroom/run.py --only breadth --instances B_2 C_2 D_2 B_3 C_3 D_3
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/validation/05-headroom/run.py --only depth --instances C_1 --budget 120
python -B experiments/validation/05-headroom/run.py --plot-only
```

Run breadth before depth: `breadth+depth` reads `breadth-best-<instance>.npy`.

## Result

Runs on 2026-12-05 (Windows, Intel Core 5 320, one BLAS thread): breadth on all 9 instances
(180 calls, every one finished within 17 s, every seed a distinct result), depth on B_1, C_1, D_1.
The full run took about 25 minutes, because every depth arm stalled long before 300 s.

### Breadth: start and warm-up variants at 20 s

Median gain over 5 seeds against the reviewed median (`tables/breadth-summary.csv`). Bold marks a
variant whose median beats the reviewed solver on all 3 instances of a family.

| Variant | B_1 | B_2 | B_3 | C_1 | C_2 | C_3 | D_1 | D_2 | D_3 |
|---|---|---|---|---|---|---|---|---|---|
| reviewed, spread best−worst seed | 1.83% | 2.75% | 1.39% | 0.37% | 0.45% | 1.06% | 0.31% | 0.52% | 0.60% |
| trusted_warmup | **+0.59%** | **+0.26%** | **+0.55%** | +0.16% | −0.14% | −0.16% | +0.26% | −0.22% | −0.19% |
| trust_start | +0.13% | −2.24% | +0.76% | −0.05% | +0.12% | +0.11% | +0.18% | −0.02% | −0.20% |
| huber_warmup | +0.47% | +0.15% | −0.36% | −0.06% | −0.05% | −0.22% | +0.21% | −0.16% | −0.09% |
| best of all 20 calls | +1.72% | +1.36% | +1.33% | +0.36% | +0.28% | +0.19% | +0.43% | +0.10% | +0.26% |
| median seconds of a call | 14.6 | 13.0 | 11.3 | 17.0 | 11.8 | 17.0 | 6.6 | 7.0 | 12.9 |

- **Trusted warm-up on B holds on all 3 instances** (median +0.26% to +0.59%). Its worst seed is
  −0.93% (B_2), against −1.39% for the reviewed solver's worst seed on B_2.
- **On C and D, no variant wins consistently.** The trusted warm-up's gain on C_1 and D_1 did not
  repeat on `_2` and `_3` (−0.14% to −0.22%). The earlier reading of "neutral on C and D" stands.
- The trust start is unstable on B: best variant on B_3, worst by far on B_2 (all 5 seeds −0.9% to −2.9%).
- The 20 s solver returns early on several instances: D_1 and D_2 at about 7 s, C_2 at 12 s, B_3 at 11 s.

### Depth: lifting until it stalls (B_1, C_1, D_1)

Against the single "reviewed, seed 0" call (`tables/headroom.md`):

| Instance | Reviewed 20 s | Best breadth | Depth | Breadth+depth | Headroom |
|---|---|---|---|---|---|
| B_1 | 3.6070e-06 | 3.5706e-06 | 3.6064e-06 | 3.5694e-06 | 1.04% |
| C_1 | 1.2672e-05 | 1.2630e-05 | 1.2595e-05 | 1.2630e-05 | 0.61% |
| D_1 | 4.2825e-05 | 4.2611e-05 | 4.2661e-05 | 4.2607e-05 | 0.51% (0.13%, see below) |

D_1 correction: the "reviewed, seed 0" call ran slowly in this run (17.0 s, as did the next one).
Two reruns on a quiet machine both returned 4.2661e-05 in 6.2 s, which equals the depth arm. Against
that value, D_1's headroom is **0.13%**.

Lifts from the same point stall fast. The 20 s and 40 s caps never rescued a failed 10 s lift
(`tables/depth-attempts.csv`):

| Instance | Improving lifts, then stall | Last improvement at |
|---|---|---|
| B_1 | 2 | 19 s (the reviewed 20 s solver already does 2) |
| C_1 | 4 | 30 s (the reviewed 20 s solver runs out of time for its second lift in 14 of 20 calls) |
| D_1 | 2 | 6 s (inside the reviewed run) |

Breadth+depth adds at most 0.03% over the best breadth point: breadth's winners are already
lift-stalled. The second lift runs out of time on C_1 in 14 of 20 breadth calls, but on C_3 in only 5,
and on C_2 never. C_1's depth gain is therefore specific to C_1, not to family C.

## Conclusion

1. **More time buys little.** The best of 20 calls is 1.3–1.7% below the reviewed median on B and
   at most 0.4% on C and D. A best-of-many value is an upper bound for one run, and on C and D it is
   inside the 0.5% run-to-run noise. These instances are close to what this pipeline can reach.
2. **B is where the gain is, and it comes from the start, not from more lifting.** The reviewed
   seeds alone span 1.4–2.8% on B, and lifting stalls after 2 lifts. The trusted warm-up beats the
   reviewed median on all 3 B instances, which agrees with the earlier course-runner recheck. **Switch it
   on for B** (the planned M1 branch).
3. **Keep the reviewed recipe on C and D.** No variant wins on all 3 instances of either family, and
   the trusted warm-up's C_1/D_1 gain did not repeat.
4. **Unused time is real but worth little on C and D.** D_1, D_2 and C_2 return 5–10 s early. A
   second start in that time could gain at most what the seed spread offers there (about 0.1–0.4%).
   On B the spread is larger, but B has less spare time (2–6 s).
5. **Depth helps only where the second lift runs out of time** (C_1, partly C_3). A speed-up would
   pay there, but it is not a family-wide gain.

Limits: in-process runs on one machine; depth is one run per arm on the `_1` instances only;
differences under about 0.5% between single runs are noise (see Setup).
