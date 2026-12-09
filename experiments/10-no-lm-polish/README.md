# 10 No LM polish

**Question.** The reviewed solver polishes twice after GNC: weighted LM on the official Huber loss,
then L-BFGS-B. Since L-BFGS-B replaced BB-PGD as the final step, is the LM polish still worth its
time? Does the solver do as well or better without it?

**Why we expect something.** A solo trace (2026-12-10, one run per instance, outside the course
runner) started L-BFGS-B directly from the GNC endpoint:

| Instance | LM + L-BFGS-B (reviewed) | L-BFGS-B alone | Score difference |
|---|---|---|---:|
| B_1 | 3.7289e-6 in 2.14 s | 3.7300e-6 in 0.89 s | +0.03% (worse) |
| C_1 | 1.2796e-5 in 2.27 s | 1.2794e-5 in 1.25 s | −0.02% (better) |
| D_1 | 4.3125e-5 in 1.27 s | 4.3093e-5 in 0.55 s | −0.07% (better) |

So L-BFGS-B alone ends within ±0.07% of the two-stage result in 40–55% of the time.

**Why we may not see much.** Experiment 06 (speed at 5 s) found that even a ×4 faster 5 s solver
gains nothing beyond noise. Experiment 05 (headroom) found that more time barely helps at 20 s,
because lifting stalls on its own. If the arm wins, it should be because L-BFGS-B ends in a slightly
different minimum, or because lifting starts earlier, not because of the saved time alone.

**Setup.** Branch `experiments/no-lm-polish`, from `origin/feature/team-integration` at `229cd76`.
Control: the reviewed solver `solvers/gnc_v5_lbfgsb_combined_lifting.py`. Arm:
`solvers/gnc_v5_lbfgsb_no_lm_polish.py`, which removes only the `polish lm` step through the solver's
`wrap_recipe` hook (as in experiment 09). The time flows differently on the two routes:

- **20 s:** the upstream ends earlier, so the first lift starts earlier, and a second lift is more
  likely to fit before 17 s.
- **5 s:** the upstream already ends before its 2.75 s deadline (smoke probe on C_1: 2.55 s reviewed,
  2.06 s arm), and the lift keeps its 1.5 s cap, so most of the saved time goes unused. A gain at 5 s
  would have to come from L-BFGS-B ending in a different layout that lifts better.
- **Squared loss (A):** L-BFGS-B alone after the MDS start. This is a guard; no change is expected.

## Decision rules, fixed before the run

The arm becomes a candidate (for a separate solver milestone) at a budget (5 s or 20 s, judged
separately) if, for every Huber family (B, C, D), over its 3 instances × 5 passes:
1. the pooled median paired change is at most −0.3%, or (for this simplification only) at most
   +0.01% *and* rule 2 holds for at least one family at that budget with a pooled median of −0.3% or better;
2. at least 2 of the 3 instances have a median paired change below −0.01% (better);
3. every run returns on time with status `ok`;

and the guard holds: on A, every instance's median paired change is within ±0.01%.

Rule 1's second clause lets a family tie as long as another family clearly gains, because the arm
removes a stage rather than adding one. A result where every family ties is reported as "no
difference": whether to simplify the solver then is a team decision, not a result of this experiment.

## Part probe (`probe.py`)

**Process.** `probe_run.py` once per arm, instance (A_1, B, C, D × `_1` to `_3`) and budget (5 s,
20 s), each in a fresh process with one thread, outside the course runner. It explains the course
part and is not a score.

| File | Made by |
|---|---|
| `tables/probe.csv`, `tables/probe.md` | per arm, instance and budget: when GNC, LM polish and the upstream end; best upstream objective; when lift 1 starts; each lift's status and gain; final objective |

## Part course (`course.py`)

**Process.** Both solvers through the course runner (fresh process, one CPU thread, as graded) on
all 12 public instances at 5 s and 20 s, 5 passes. In each pass the two arms run back to back on an
instance, and the arm order alternates with the pass. Score: paired change, the % by which the
arm's objective is above (−: better) or below the reviewed one in the same pass. Ties are within
0.01%, the course's tolerance. Adapted from experiment 09's `course.py`.

| File | Made by |
|---|---|
| `tables/course.csv` | one row per run: instance, budget, pass, arm, objective, seconds, status |
| `tables/course-summary.csv`, `tables/course.md` | per instance: medians, paired change, better / tie / worse; per family: the numbers the rules use |
| `figures/course.png` | paired change per pass and instance |

## Reproduce

Run on a quiet machine. From the repository root:

```sh
.venv/bin/python -B -m unittest tests.test_no_lm_polish -v
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -B experiments/10-no-lm-polish/run.py --only probe    # about 8 minutes
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -B experiments/10-no-lm-polish/run.py --only course   # about 35 minutes
.venv/bin/python -B experiments/10-no-lm-polish/run.py --plot-only
```

## Result

Run 2026-12-10, both parts, on one Linux machine (12 logical CPUs, nothing else running), Python 3.14
with the pinned NumPy and SciPy. Tables in `results/10-no-lm-polish/tables/`. All 240 course runs
returned `ok`; the slowest took 4.22 s at 5 s and 15.3 s at 20 s. The A guard holds: every A run
tied (objectives equal to 9 significant digits).

**Against the decision rules: the arm is not a candidate at either budget.**

| Family | 5 s pooled median | 5 s instances better | 20 s pooled median | 20 s instances better |
|---|---:|---:|---:|---:|
| B | −0.23% | 2 of 3 | **−0.48%** | 2 of 3 |
| C | +0.01% | 1 of 3 | +0.05% | 1 of 3 |
| D | −0.01% | 2 of 3 | +0.00% | 1 of 3 |

- **5 s:** no family reaches −0.3%, so rule 1 fails for every family.
- **20 s:** B passes rules 1 and 2. C fails rule 1 (+0.05% is above the +0.01% tie allowance) and
  rule 2; D fails rule 2.

**Per instance (median paired change over 5 passes; − is better for the arm):**

| | B_1 | B_2 | B_3 | C_1 | C_2 | C_3 | D_1 | D_2 | D_3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 s | −0.28% | +0.40% | −0.14% | −0.35% | +0.12% | +0.17% | −0.05% | +0.17% | −0.12% |
| 20 s | −1.35% | −0.48% | +0.45% | +0.05% | −0.32% | +0.11% | +0.12% | −0.45% | +0.00% |

Over the 9 Huber instances the median change is −0.05% at 5 s and 0.00% at 20 s.

**What the probe explains.**
- **The 20 s results are deterministic, so each instance is one outcome, not a noisy sample.** At
  20 s both arms finish every stage before the deadline, so 7 of the 9 instances gave the same
  change in all 5 passes (figure). The spread across instances (−1.35% to +0.45%) is therefore not
  timing noise. Starting lifting from a slightly different layout sends it to a different result,
  better on some instances and worse on others.
- **The upstream ends 0.5–1.5 s earlier,** and on D_3 at 20 s 8 s earlier (the reviewed LM polish
  took until 9.2 s there). The best upstream objectives of the two arms agree within 0.26%.
- **The earlier start doesn't buy more lifting.** At 20 s, second lifts improved on 5 instances in
  the reviewed arm and on 4 in the arm. At 5 s the lift keeps its 1.5 s cap.
- **The lift gains change by up to ±1 point per instance** (B_1 5 s: +2.55% → +3.56%; D_2 5 s:
  +0.62% → +0.35%), with no consistent direction outside B.

## Conclusion

Removing the LM polish doesn't improve the solver on the public instances; on average it's neutral
(medians −0.05% and 0.00%). B at 20 s gains (−0.48% pooled), but the gain is carried by B_1 and
B_2 while B_3 loses 0.45%, and with one deterministic outcome per instance that's weak evidence
for a B-only rule. The reviewed solver keeps its LM polish.

Two points for the team:
- **The result is a tie, so simplifying is a team decision** (see the rules). The arm is one stage
  shorter, and its upstream is never slower. On D_3 at 20 s the reviewed LM polish ran for about 7 s.
  If hidden instances are larger, LM's run time is a deadline risk that L-BFGS-B, with its own deadline
  guard inside every evaluation, does not have to the same degree.
- **The lift's outcome depends sensitively on the layout it starts from** (changes of ±1 point from a
  ±0.26% different starting layout). That matches experiments 05 (random starts) and 06 (late
  branching) on the parallel exploratory branches. Small differences before lifting decide where
  lifting lands; the direction can't be predicted from the score before lifting.
