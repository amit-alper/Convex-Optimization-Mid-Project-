# 09 Best of two starts

**Question.** Does a second start help the reviewed solver on the public instances? The arm runs the
reviewed start and trusted MDS (MDS-MAP with shortest paths over d / trust, the refinement work's
start), warms both up, keeps the one with the lower official objective, and runs GNC, polish and
lifting once from it.

**Why this and not a full best of two solvers.** Running `trusted_mds_lm` and GNC + lifting side by
side and keeping the better result would split the 20 s between two complete solvers. Splitting
lost every time it was tried: three 5 s runs lost to one 20 s run (5 better / 1 tie / 12 worse, scratch run of
2026-12-05), and experiment 05 found that more lifting time beats more starts. GNC + lifting also beat
`trusted_mds_lm` alone on C_1 at 20 s (`docs/archive/integration-plan.md`). This arm pays only for one
extra start and warm-up. This was step 4 of `docs/archive/team-integration.md`, never run until now.

**Setup.** Branch `experiments/best-of-starts`, started from `experiments/start-ideas` at `6cce4c5`
(it carries experiments 05-08). Control: the reviewed solver
`solvers/final/combined_solver.py`. No solver file changes. The arm (`best_of_two.py`)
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
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/starts/09-best-of-starts/run.py --only choice   # about 4 minutes
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/starts/09-best-of-starts/run.py --only course   # about 35 minutes
python -B experiments/starts/09-best-of-starts/run.py --plot-only
python -B experiments/starts/09-best-of-starts/best_of_two.py course_package/public/B_1.npz 20   # one probe
```

## Result

Run 2026-12-08, both parts. Tables in `results/starts/09-best-of-starts/tables/`.

**Choice (one probe per instance).** At 5 s trusted MDS never fit, as expected, so the arm is the
reviewed solver there. At 20 s it ran everywhere and was kept on B_1 (warmed −0.3%) and B_3 (warmed
−3.9%). Everywhere else it warmed worse (B_2 +32%, C +56% to +74%, D +0.3% to +43%) and the reviewed
start was kept. On C the second start ended at about 4.7 s instead of 1.8 s, on D at about 2.0 s
instead of 0.8 s.

**Course (20 s, 5 passes).**

| Family | Pooled paired change, median | Instances with a better median | not ok | Rules |
|---|---|---|---|---|
| B | −0.07% | 2 of 3 | 0 | fails rule 1 |
| C | +0.02% | 0 of 3 | 0 | fails rules 1 and 2 |
| D | −0.02% | 2 of 3 | 0 | fails rule 1 |

Per instance:
- **B_1** −0.60%, better in 5 of 5. The trusted MDS start leads to a better final result.
- **B_3** +0.93%, worse in 5 of 5. The trusted MDS start warmed 3.9% lower, yet ends worse.
- **B_2** −0.07% (3 / 0 / 2). The reviewed start is kept; the difference is timing noise.
- **C** +0.01% to +0.22%, 0 of 3 better. The reviewed start is kept, but GNC starts about 3 s later.
- **D** −0.05% to +0.02%, within the reviewed solver's own pass-to-pass spread (about 0.2% on D_1).

All 90 runs returned `ok`, the slowest at 16.98 s.

## Conclusion

The best-of-two arm fails the decision rules on B, C and D. All three families keep the reviewed start, and no
solver milestone follows from this experiment.

The lower warmed objective is not a reliable way to choose the start. On B it picked trusted MDS twice, and
the two picks went opposite ways (B_1 −0.6%, B_3 +0.9%), so they cancel. On C and D the arm almost
always keeps the reviewed start and only pays for the second start with lost GNC time. A later attempt would
need a choice that predicts the final result (for example a short GNC run from each start), not a
different share of the time.
