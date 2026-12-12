# 11 · Ensemble of random-weight rubber-band starts

**Question.** On the Huber instances with spread-out anchors (C, D), the solver starts from one
rubber-band layout: a harmonic embedding where every measured edge is a spring of strength 1, then
the spread step (`spread_rubber_band_start`). If we draw the spring weights at random around 1 and
keep the best of several starts, do we reach better local minima?

**Answer: not enough to be worth adding to the solver.** Equal weights are already a good start:
most random starts end worse. The best of a few starts gains about 0.1% (median), choosing it needs
almost the whole upstream pipeline per start, and the gain does not survive lifting on 4 of 6
instances. Random *weights* do work far better than random *position* noise of the same size.

## Method

- **Starts** (`solvers/initialization/noisy_harmonic.py`). Weights w = exp(σZ − σ²/2), Z ~ N(0,1):
  positive, mean 1, and σ = 0 is exactly the reviewed start (unit test). Arms σ = 0.25, 0.5, 1,
  32 seeds each. **Control:** the unit-weight rubber band plus white Gaussian noise on the positions,
  scaled per seed to the same RMS displacement as the σ = 0.5 weights (32 seeds). Every start then
  goes through the unchanged spread step.
- **Part `sweep`**: each start runs through the upstream pipeline `gnc_v5_lbfgsb` (squared warm-up,
  GNC, LM polish, L-BFGS-B), no lifting, with only the start replaced (`with_start`, a
  `wrap_recipe`). At a 20 s budget upstream converges in 2–3.5 s and returns bit-identical results at
  20 s and 40 s, so a score depends on the start only. The reviewed start is run 3 times as a check.
  786 runs on C_1–C_3, D_1–D_3.
- **Part `lifting`**: for each instance, the reviewed start and the 3 starts with the best upstream
  score run through the full reviewed solver (`gnc_v5_lbfgsb_combined_lifting`) at the official
  20 s budget, twice each (these runs are timed, so they show timing noise).
- **Part `analysis`**: gains vs the reviewed start (positive = lower objective); the exact expected
  best of K starts (reviewed + K−1 random) via order statistics; choosing the start by an earlier
  stage's score (Monte Carlo over subsets); Spearman correlation of each stage with the final
  upstream score; layout movement in median edge lengths.

All numbers: [`tables/summary.md`](../../../results/starts/11-harmonic-weight-ensemble/tables/summary.md).
Raw rows: `tables/sweep.csv`, `tables/lifting.csv`. Final layouts are saved to
`results/starts/11-harmonic-weight-ensemble/positions/` (not tracked: about 24 MB).

## Results

**1. The upstream is repeatable.** The 3 reviewed-start runs agree within 0.0099% (C_1) and below
0.0002% elsewhere, under the 0.01% course tie tolerance.

**2. Most random starts end worse than equal weights.** Median gain vs the reviewed start:

| | C_1 | C_2 | C_3 | D_1 | D_2 | D_3 |
|---|---:|---:|---:|---:|---:|---:|
| σ = 0.25 | −0.42% | −0.27% | −0.51% | −0.00% | +0.02% | −0.10% |
| σ = 0.5 | −0.56% | −0.39% | −0.72% | +0.04% | −0.05% | −0.17% |
| σ = 1 | −0.60% | −0.38% | −0.66% | +0.07% | −0.09% | −0.13% |
| jitter (control) | −1.35% | −1.33% | −2.05% | −0.31% | −0.41% | −0.87% |

The random-weight starts beat the control everywhere, by about 0.8–1.4 points on C. Weight noise
moves the soft, large-scale modes of the layout (δx ≈ −L_ff⁻¹ δL x); white noise of the same size
mostly creates local damage that spread and GNC cannot fully undo. The reviewed start beats
81–97% of the random-weight starts on C_1 and C_3 and 66–78% on C_2; on D it is near the middle.

![Final upstream objective of every start](../../../results/starts/11-harmonic-weight-ensemble/figures/finals.png)

**3. Best-of-K gains are small at affordable K.** Expected gain of the best of K starts (reviewed +
K−1 random), with an oracle choice by the converged upstream score. The σ with the best curve is picked
per instance after the fact, so these numbers are optimistic:

| K | C_1 | C_2 | C_3 | D_1 | D_2 | D_3 | median |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0.05% | 0.09% | 0.03% | 0.10% | 0.06% | 0.03% | 0.05% |
| 4 | 0.14% | 0.22% | 0.08% | 0.20% | 0.12% | 0.09% | **0.13%** |
| 16 | 0.36% | 0.55% | 0.24% | 0.36% | 0.22% | 0.24% | 0.30% |

The planned bar for continuing was a median gain of at least 0.3% at K ≤ 4. It is reached only near
K = 16.

![Best-of-K ensemble gain](../../../results/starts/11-harmonic-weight-ensemble/figures/best_of_k.png)

**4. Choosing needs almost the full upstream.** Rank correlation with the final upstream score:
init 0.04–0.86, warm-up −0.06–0.73, after GNC 0.38–0.94, after LM polish 0.55–0.99. Picking by
the init or warm-up score is *worse than keeping the reviewed start* on 4 of 6 instances. Only the
LM-polish score picks nearly as well as the oracle (except D_3, about half). So each candidate costs nearly a full upstream
run: about 3.4 s on C_1 and 2 s on D_1 when run alone. At 5 s there is no room. At 20 s that time
comes out of lifting, which gains about 1–1.4% on these instances.

**5. The upstream gain mostly does not survive lifting.** Full 20 s solver, gain vs the mean of the
reviewed start's two timed runs (the reviewed runs themselves differ by up to ±0.34% on C):

| Instance | Upstream gain of the 3 best starts | 20 s final gain (2 runs each) |
|---|---|---|
| C_1 | +0.34 to +0.40% | all 6 runs worse: −0.24 to −0.83% |
| C_2 | +0.54 to +0.62% | all 6 runs better: +0.22 to +0.97% |
| C_3 | +0.23 to +0.30% | mixed: −0.31 to +0.39% |
| D_1 | +0.35 to +0.42% | mixed: −0.26 to +0.05% |
| D_2 | +0.22 to +0.27% | mixed: −0.07 to +0.19% |
| D_3 | +0.22 to +0.31% | mixed: −0.52 to +0.20% |

Even the three best of the 128 random starts per instance (an expensive oracle) give a lasting gain
only on C_2. Changing the start
also moves the lifting entry time (for example 3.0–5.5 s on D_1), which changes how much time
lifting gets.

**6. Many different layouts score almost the same.** Final layouts from random-weight starts differ
from the reviewed one by 0.4–1.1 median edge lengths RMS per sensor, while their scores stay within
about 2%. The
objective is flat across these basins. This matches session finding 1 in
`docs/session-2026-11-25.md`: the objective cannot tell layouts apart.

## Conclusion

Do not add a random-weight ensemble to the solver. The affordable ensemble (K ≤ 4) gains about
0.13% before lifting, choosing a start costs almost a full upstream run, and the gain is not
reliably there after lifting. Equal weights are a strong default.

This agrees with experiments 08 (start ideas) and 09 (best of two starts): on the public instances, a different or additional start does not beat the reviewed one once lifting runs.

Possible follow-ups, not tested here:
- Random weights as a *perturbation* in a perturb-and-repolish loop (basin hopping) late in the
  20 s budget. They beat white noise by a wide margin here.
- C_2 is the one instance that gained after lifting: what about its geometry differs?

## Reproduce

From the repository root, with the pinned environment (`requirements.txt`). Each part prints
progress. On 12 logical CPUs, sweep took about 22 min with 10 workers and lifting about 5 min.

```sh
.venv/bin/python -B -m unittest tests.test_noisy_harmonic -v
.venv/bin/python -B experiments/starts/11-harmonic-weight-ensemble/run.py --only sweep --workers 10
.venv/bin/python -B experiments/starts/11-harmonic-weight-ensemble/run.py --only lifting --lift-workers 4
.venv/bin/python -B experiments/starts/11-harmonic-weight-ensemble/run.py --only analysis
```

Smoke run (about 15 s): `run.py --only sweep --instances C_1 --sigmas 0.5 --k 2 --repeats 2`.
The script pins every numerical library to one thread (`settings.py`). The sweep is deterministic;
the lifting runs are timed, so their numbers vary slightly between runs and machines.

Files: `run.py` (entry), `sweep.py`, `lifting.py`, `analysis.py`, `settings.py` (paths, thread
setup, instance list).
