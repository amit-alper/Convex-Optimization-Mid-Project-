# 06 · Late branching: perturb and repolish the converged layout

**Question.** The solver follows one optimization path. If we branch from the converged planar
layout (the upstream incumbent, where lifting starts), perturb it, and polish it again, do the
extra paths reach better minima? And is that a better use of time than lifting?

**Answer.** Branches do find better minima: the best perturbation (random edge-weight noise)
improves the incumbent in most branches, by about 0.05–0.5% each. But **lifting is 4–11 times
better at equal time** (0.7–3.8% from the same incumbent), so branches should not replace it.
They can only add value in the time the 20 s solver leaves unused *after* lifting: 2.5–11 s on
8 of 9 instances. That is the follow-up to test.

## Method

Code: `solvers/optimizers/perturb_repolish.py` (tests: `tests/test_perturb_repolish.py`).

- **Incumbent** (part `incumbents`, sequential). The converged upstream `gnc_v5_lbfgsb` at a 20 s
  budget, which is deterministic (experiment 05). Huber instances B, C, D, 3 each.
- **Branch** = perturb, then repolish (LM on the official loss until it stalls, then L-BFGS-B, as
  at the end of `gnc_v5`). The incumbent is always kept (`Budget`), so a branch never makes the
  result worse.
- **Perturbations**, each at 2–3 strengths, 16 seeds per strength:
  - `weights`: 10 LM iterations on the official IRLS weights times log-normal factors with mean 1
    (σ = 0.5, 1). This changes the loss, not the positions.
  - `modes`: a random combination of the 20 softest eigenvectors of the grounded Huber-weighted
    Laplacian at the incumbent (RMS move 0.5, 1, 2 median edge lengths).
  - `jitter`: independent Gaussian moves of every sensor (RMS 0.25, 0.5 median edge lengths).
  - **Control** `none`: repolish the incumbent with no perturbation.
- **Lifting baseline.** The reviewed 20 s lifting policy (first lift and the gated repeat,
  `finish_repeated_lifting`) from the same incumbent, with the time the solver has left after upstream.
- **Timing.** Lifting, the control, and two branches of every variant run solo (part `incumbents`);
  the 1,008 sweep branches run in parallel (part `branches`) and only their scores are used.
- **Analysis.** The exact expected best of K branches (order statistics, incumbent kept), and the
  gain of as many branches as fit in lifting's time.

All numbers: [`tables/summary.md`](../../results/06-late-branch-perturbation/tables/summary.md).

## Results

**1. Repolishing alone gains nothing.** The control gained exactly 0.000% on all 9 incumbents, so
every branch gain below comes from reaching a different basin, not from extra polishing.

**2. Random branches usually find a better minimum.** Branches improving the incumbent by more than
0.01%, and the median gain per branch:

| Perturbation | B | C | D |
|---|---|---|---|
| weights σ = 0.5 | 48/48, +0.12 to +0.28% | 43/48, +0.05 to +0.08% | 46/48, +0.06 to +0.09% |
| weights σ = 1 | 46/48, +0.19 to +0.54% | 28/48, −0.01 to +0.10% | 34/48, +0.03 to +0.12% |
| modes 2 | 41/48, +0.08 to +0.25% | 22/48, −0.10 to +0.05% | 15/48, −0.09 to −0.01% |
| jitter 0.5 | 40/48, +0.09 to +0.19% | 24/48, −0.03 to +0.06% | 20/48, −0.04 to +0.02% |

Weight noise is the best perturbation, as in experiment 05: it changes which edges the layout
trusts, and the layout moves along its own soft directions. The Laplacian soft modes, the designed
"move the big bends" step, did worst.

**3. Lifting is far better at equal time.** Expected gain of the best of the branches that fit
into the time lifting takes, at the best strength of each perturbation:

| | B_1 | B_2 | B_3 | C_1 | C_2 | C_3 | D_1 | D_2 | D_3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| lifting time (s) | 11.9 | 9.8 | 6.7 | 10.2 | 7.8 | 13.1 | 5.0 | 3.7 | 4.8 |
| **lifting** | **+2.55%** | **+2.85%** | **+3.79%** | **+1.32%** | **+0.82%** | **+0.83%** | **+1.09%** | **+0.72%** | **+0.96%** |
| weights σ = 1 | +0.62% | +0.42% | +0.72% | +0.18% | +0.10% | +0.07% | +0.17% | +0.12% | +0.10% |
| modes 2 | +0.34% | +0.34% | +0.36% | +0.10% | +0.08% | +0.05% | +0.09% | +0.02% | +0.00% |
| jitter 0.5 | +0.31% | +0.34% | +0.54% | +0.16% | +0.12% | +0.06% | +0.09% | +0.12% | +0.05% |

The best-of-K curves flatten quickly (figure), so more branches would not close the gap. A branch
costs about 0.6–3.5 s solo (one variant on D_3 took 10 s).

![Best of K branches vs lifting at equal time](../../results/06-late-branch-perturbation/figures/gain_vs_time.png)

**4. The 20 s solver leaves time unused after lifting.** Internal deadline 17 s, minus upstream and
lifting (solo times): B_1 2.5 s, B_2 4.3 s, B_3 8.0 s, C_1 3.7 s, C_2 6.6 s, C_3 0.1 s, D_1 9.6 s,
D_2 11.3 s, D_3 2.9 s. Filled with weight-noise branches (σ = 1), the measured gains from the
pre-lift incumbent suggest about +0.1 to +0.3% (+0.77% on B_3). This is an estimate: the lifted
incumbent sits in a better basin, and branches from it may gain less.

## Conclusion

Keep lifting as the escape step. Do not split its time with random branches. Random edge-weight
branches are a reasonable way to **fill the time left after lifting** on the 20 s route, and the
next experiment should check that directly: branch from the lifted incumbent, then compare the full
solver with and without the branches in paired timed runs. At 5 s there is no spare time for either.

## Reproduce

From the repository root with the pinned environment. On 12 logical CPUs, `incumbents` takes about
6 min (sequential) and `branches` about 10–15 min with 10 workers.

```sh
.venv/bin/python -B -m unittest tests.test_perturb_repolish -v
.venv/bin/python -B experiments/06-late-branch-perturbation/run.py --only incumbents
.venv/bin/python -B experiments/06-late-branch-perturbation/run.py --only branches --workers 10
.venv/bin/python -B experiments/06-late-branch-perturbation/run.py --only analysis
```

Branch scores are deterministic. Lifting and all times are wall-clock, so they vary a little between
runs and machines. Incumbents and soft modes are saved to `results/06-late-branch-perturbation/state/`
(not tracked). Files: `run.py` (entry), `incumbents.py`, `branches.py`, `branching.py` (one branch),
`analysis.py`, `settings.py` (paths, instances, variants).
