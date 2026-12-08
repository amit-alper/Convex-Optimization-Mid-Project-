# 09 Best of two starts

**Question.** Does a second start help the reviewed solver on the public instances? The arm runs the
reviewed start and trusted MDS (MDS-MAP with shortest paths over d / trust, the refinement work's
start), warms both up, keeps the one with the lower official objective, and runs GNC, polish and
lifting once from it.

**Why this and not a full best of two solvers.** Running `trusted_mds_lm` and GNC + lifting side by
side and keeping the better result would split the 20 s between two complete solvers. Splitting
lost every time it was tried: three 5 s runs lost to one 20 s run (5 better / 1 tie / 12 worse, scratch run of
2026-12-05), and experiment 05 found that more lifting time beats more starts. GNC + lifting also beat
`trusted_mds_lm` alone on C_1 at 20 s (`docs/integration-plan.md`). This arm pays only for one
extra start and warm-up. This was step 4 of `docs/team-integration.md`, never run until now.

**Setup.** Branch `experiments/best-of-starts`, started from `experiments/start-ideas` at `6cce4c5`
(it carries experiments 05-08). Control: the reviewed solver
`solvers/gnc_v5_lbfgsb_combined_lifting.py`. No solver file changes. The arm (`best_of_two.py`)
replaces the start through the solver's `wrap_recipe` hook:

1. Reviewed start, then the reviewed squared warm-up, on the full budget, exactly as in the reviewed solver.
2. In at most half of the time left (`SECOND_SHARE = 0.5`): edge trust, trusted MDS, the same warm-up.
   It is skipped at no cost when trusted MDS's own time estimate does not fit that share.
3. Keep the start with the lower warmed objective. The warm-up step is removed from the steps, so
   GNC starts from the warmed point and the warm-up is not paid twice.

Squared-loss instances (A) run the reviewed solver unchanged. `initialization/trusted_starts.best_of_starts`
is not used as it is: it gives each start an equal slice of half the time, so the reviewed start
would get about a quarter and could be cut short (C_1's start and warm-up take about 1.3-1.8 s).
The order here follows the recommendation of the trust-initializer follow-up
(tag `research/trust-initializer-fixed-work`).

**Known before the run (smoke test, 2026-12-08).**
- **At 5 s the arm is the reviewed solver.** The upstream stages end at 2.75 s (1.5 s is kept for
  the lift), so half the time left is about 1.2 s on B and D. Trusted MDS needs about 1.3 s there by its own estimate.
  It never runs, so the course part runs at 20 s only.
- At 20 s, trusted MDS runs on B, C and D. Measured once without the solver around it: 1.0 s on
  B and D, 3.0-4.8 s on C, and on C_1 more than its 3.5 s estimate.
- One probe at 20 s: B_1 kept trusted MDS (warmed 0.3% lower than the reviewed start). C_1 and D_1 kept
  the reviewed start. On C_1 the second start ended at 4.9 s, so GNC there starts about 3 s later.

## Decision rules, fixed before the run

The arm becomes a candidate (for a separate solver milestone) for a family (B, C or D) if, at 20 s,
over its 3 instances × 5 passes:
1. the pooled median paired change is at most −0.3%;
2. at least 2 of the 3 instances have a median paired change below −0.01% (better);
3. every run returns on time with status `ok`.

A family that fails the rules keeps the reviewed start. Using the arm on B only is allowed, because
the solver can see collinear anchors. A choice by family letter is not allowed.

## Part choice (`choice.py`)

**Process.** `best_of_two.py` as a probe (fresh process, one thread), once per Huber instance at 5 s
and 20 s. One run each, outside the course runner. It explains the course part and is not a score.

| File | Made by |
|---|---|
| `tables/choice.csv`, `tables/choice.md` | per instance and budget: warmed objective of each start, when each ended, trusted MDS status, start kept, final objective |

## Part course (`course.py`)

**Process.** Both solvers through the course runner (fresh process, one CPU thread, as graded) on
B, C, D × `_1` to `_3` at 20 s, 5 passes. In each pass the two arms run back to back on an
instance, and the arm order alternates with the pass. Score: paired change, the % by which the
arm's objective is above or below the reviewed one in the same pass. Ties are within 0.01%, the course's tolerance.

| File | Made by |
|---|---|
| `tables/course.csv` | one row per run: instance, budget, pass, arm, objective, seconds, status |
| `tables/course-summary.csv`, `tables/course.md` | per instance: medians, paired change, better / tie / worse; per family: the numbers the rules use |
| `figures/course.png` | paired change per pass and instance |

## Reproduce

Run on a quiet machine, from Windows Terminal (`run_all.cmd` does both parts, about 40 minutes):

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/09-best-of-starts/run.py --only choice   # about 4 minutes
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/09-best-of-starts/run.py --only course   # about 35 minutes
python -B experiments/09-best-of-starts/run.py --plot-only
python -B experiments/09-best-of-starts/best_of_two.py course_package/public/B_1.npz 20   # one probe
```

## Result

Not run yet.

## Conclusion

Not run yet.
