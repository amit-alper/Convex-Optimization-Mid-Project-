# 06 Speed at 5 s: would a faster solver pay off?

**Question.** Experiment 05 showed that more time barely helps at 20 s: lifting stalls on its own.
Would speed help at the 5 s budget, where the lift gets only 1.5 s? Before anyone writes speed-up
code (sparse-structure reuse, an LU solve, JAX), measure what an N× faster solver would gain.
- The gain at ×1.25 (the realistic NumPy/SciPy speed-up) is about 0.5% or more on a family: the speed work pays; start with
  the sparse-structure reuse in weighted LM (`experiments/speed/optimization_performance`, priority 1).
- Only ×2 or more helps: a speed-up must be large (compiled kernels), and its cost (JIT compilation in a
  fresh 5 s process, a new dependency) has to be weighed against that gain.
- Nothing helps even at ×4: skip speed work and spend the effort on the start (B).

**Setup.** Branch `experiments/headroom-5s-speed`, started from `experiments/headroom-extended-time`
at `a3c1338`. Nothing graded changes. Runs use one BLAS thread, on the 9 Huber instances
(B, C, D × `_1` to `_3`). Three parts: `speedup` (the 5 s solver N× faster or slower), `speedup20`
(the same for the 20 s solver) and `course` (5 s against 20 s as graded, plus a probe of C_3).

**How a speed-up is emulated.** A solver N times faster does N times the work in the same wall time.
`speedup.run_scaled` runs the reviewed 5 s recipe (`solvers/final/short_lifting.py`) with
every time setting multiplied by N: the budget (5 s), the lift escape (1.5 s), and its curvature cap
(0.1 s). All stage shares are fractions of the budget, so they scale with it. Only reserves of 5–15 ms
stay fixed. N = 1 is the reviewed 5 s solver exactly. A check on B_1 and D_1: the emulated
path at N = 1 matched the reviewed solver to within 0.1–0.2%, less than the spread between repeats of
either one (0.9% on B_1, 0.2% on D_1).

The emulation assumes every part speeds up equally. A real speed-up is uneven, so read N as the
overall factor Liam's profile estimates (1.12–1.28× at 5 s for sparse-structure reuse).

## Reproduce

The recorded results come from `confirmation.cmd` (about 90 minutes), run from Windows Terminal on a
quiet machine on AC power, with PyCharm, browsers and other programs closed. The runs depend on
wall-clock deadlines, so background load changes the results (see "First run" below).

```sh
experiments\speed\06-speed-at-5s\confirmation.cmd                                   # all parts; log in %TEMP%\exp06-confirmation.log
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/speed/06-speed-at-5s/run.py --only speedup --factors 0.5 0.75 1 1.25 1.5 2 4 --repeats 5
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/speed/06-speed-at-5s/run.py --only speedup20   # N = 0.5 to 2, 3 repeats
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/speed/06-speed-at-5s/run.py --only course      # 5 repeats, 20 probes
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/speed/06-speed-at-5s/run.py --only speedup --instances B_1 --factors 1 2 --repeats 2   # quick check
python -B experiments/speed/06-speed-at-5s/run.py --plot-only                       # redraw tables and figures from the saved runs
```

## Parts

**speedup.** The reviewed 5 s solver at N = 0.5, 0.75, 1, 1.25, 1.5, 2, 4 (N < 1 is a slower
machine), 5 repeats per instance, the order reversed every other repeat against drift. In-process.
Gain = % lower median objective than the reviewed 5 s solver (N = 1). The 5 s → 20 s gap is measured
against the reviewed 20 s solver: the median of its 5 seeds in experiment 05
(`results/validation/05-headroom/tables/breadth.csv`).

**speedup20.** The same emulation for the reviewed 20 s solver
(`solvers/final/combined_solver.py` at 20 s): the budget, the cap of each lift (10 s), the
time a lift needs to start (2 s) and the curvature cap (2 s) all × N. N = 0.5, 0.75, 1, 1.5, 2,
3 repeats, in-process. Gain is against N = 1.

**course.** The reviewed combined solver through the course runner (a fresh process and one CPU
thread, exactly as graded) at 5 s and 20 s, 5 repeats per instance. Then the C_3 probe: the reviewed
5 s solver 20 times on C_3, each in a fresh process (`probe.py`) that saves the stage log, so a bad
run would show which stage went wrong.

**Outputs** in `results/speed/06-speed-at-5s/`:

| File | Made by |
|---|---|
| `tables/speedup.csv` | one row per run: factor, repeat, objective, seconds, lift status |
| `tables/speedup-summary.csv`, `tables/speedup.md` | per instance and factor: median objective, gain, share of the 5 s → 20 s gap closed |
| `figures/speedup.png` | gain over the reviewed 5 s against N, one line per instance |
| `tables/speedup20.csv`, `speedup20-summary.csv`, `speedup20.md`, `figures/speedup20.png` | the same for the 20 s solver |
| `tables/course.csv`, `tables/course.md`, `figures/course.png` | course-runner runs at 5 s and 20 s, one row per run, and the medians |
| `tables/c3-probe.csv`, `tables/c3-probe-logs.json` | the 20 C_3 probe runs and their stage logs |

## Result

Confirmation run on 2026-12-05, 16:34–18:03 (Windows, Intel Core 5 320, one BLAS thread, quiet machine):
315 speedup runs, 135 speedup20 runs, 90 course-runner runs and 20 probes. No errors; every
course-runner run was `ok`, and every 5 s run returned within its budget (the slowest at N = 1: 4.23 s).

**The 5 s solver matches the 20 s solver, graded the official way** (`tables/course.md`, medians of 5):

| | B_1 | B_2 | B_3 | C_1 | C_2 | C_3 | D_1 | D_2 | D_3 |
|---|---|---|---|---|---|---|---|---|---|
| 20 s better by | +0.37% | +0.17% | +1.21% | −0.07% | +0.20% | −0.04% | +0.35% | +0.13% | +0.06% |
| 5 s spread | 0.87% | 0.74% | 1.14% | 0.20% | 0.29% | 0.35% | 0.27% | 0.20% | 0.25% |

The gap is −0.07% to +1.21% (median +0.17%), at the level of the 5 s run-to-run spread. Only B_3 is
clearly behind at 5 s (+1.21% here, +1.73% against the experiment 05 reference).

**A faster 5 s solver buys nothing consistent** (`tables/speedup.md`, median gain over the reviewed 5 s):

| Instance | 5 s → 20 s gap | ×0.5 | ×0.75 | ×1.25 | ×1.5 | ×2 | ×4 | ×4 returns at |
|---|---|---|---|---|---|---|---|---|
| B_1 | +0.03% | +0.23% | +0.07% | −0.06% | −0.39% | +0.10% | −0.15% | 6.8 s |
| B_2 | +0.19% | +0.42% | +0.45% | +0.45% | +0.35% | +0.34% | +0.41% | 7.9 s |
| B_3 | +1.73% | −0.84% | −0.08% | −0.07% | +0.47% | +0.63% | +0.79% | 11.9 s |
| C_1 | −0.20% | −1.92% | −0.30% | −0.33% | −0.50% | −0.37% | −0.31% | 14.7 s |
| C_2 | +0.60% | −0.48% | −0.13% | +0.08% | +0.01% | +0.07% | +0.18% | 13.7 s |
| C_3 | +0.36% | −1.02% | −0.27% | +0.05% | +0.08% | +0.22% | +0.22% | 15.4 s |
| D_1 | +0.09% | −0.16% | −0.06% | +0.28% | +0.12% | +0.26% | −0.01% | 9.5 s |
| D_2 | +0.21% | −0.36% | −0.00% | +0.01% | −0.05% | +0.03% | +0.23% | 9.7 s |
| D_3 | +0.44% | −0.28% | +0.14% | +0.02% | +0.14% | +0.16% | +0.11% | 12.7 s |

"5 s → 20 s gap" = how much lower the reviewed 20 s median (experiment 05) is than the reviewed 5 s
median; negative means the 5 s solver is already better. The 5 s solver varies by 0.2–1.4% between
its 5 repeats on one instance.

- **At the realistic ×1.25 the gain is −0.33% to +0.45%**, inside the run-to-run spread. B_2 gains
  about +0.4% at every N, slower ones included, so that is its N = 1 median being unlucky, not speed.
- **Even ×4 gives −0.31% to +0.79%.** Only B_3 rises with N (+0.47%, +0.63%, +0.79% at ×1.5, ×2,
  ×4), which closes at most half of its 1.7% gap, and only with a 2–4× faster solver.
- **The 5 s recipe does not use all of 4× the time.** With a 20 s budget it returns at a median
  11.9 s (6.8–15.4 s), and the extra time it does use gains nothing beyond noise.

**A slower machine costs little unless it is 2× slower.** At ×0.75 the 5 s solver changes by −0.30%
to +0.45%. At ×0.5 it loses up to 1.92% (C_1), 1.02% (C_3) and 0.84% (B_3). The 20 s solver at ×0.5
loses up to 0.92% (`tables/speedup20.md`); on C_1 and C_3 its first lift then fails in all 3 runs.

**A faster 20 s solver buys nothing either.** At ×1.5 and ×2 the 20 s solver changes by −0.73% to
+0.53%, with no instance improving at both factors by more than 0.5%.

**No C_3 outliers.** All 20 probe runs on C_3 were normal (1.4007–1.4050e-05, a 0.3% range, each
4.22 s), and so were all other runs: no run was more than 2.4% above its group's median.

### First run

The first run (2026-12-05, from PyCharm's terminal while other programs were open) had 225 runs at
N = 1–4. It reached the same conclusions, with two differences: 2 of its 5 reviewed 5 s runs on C_3
ended 35% and 58% worse (1.905e-05 and 2.228e-05 against about 1.40e-05), and C_3 seemed to gain
steadily with N (+0.50% at ×4). Neither came back on the quiet machine: 0 bad runs on C_3 in 20 probes, 5 course-runner
runs and 35 speedup runs, and C_3 gains +0.22% at ×4. Background load most likely slowed GNC past its
deadline in those 2 runs (replays had shown the end of GNC drifting between 1.4 and 2.1 s against the
2.75 s upstream deadline). That run's tables were replaced by the confirmation run.

## Conclusion

1. **Do not pursue speed-ups (sparse reuse, LU, JAX) for the objective.** At the realistic ×1.25
   they gain nothing beyond noise, and at 5 s the solver already matches the 20 s result. Only B_3
   gains (+0.6–0.8%), and only at ×2–4, which needs compiled kernels and their JIT cost in a fresh
   5 s process. On these instances, speed work pays only by making room for a new stage (see
   "When speed would help" below).
2. **Speed is not needed as insurance against a slower grading machine.** A 25% slower machine costs at
   most 0.3%. Only a 2× slower one costs up to 1.9%.
3. **The extra 15 s at 20 s buy about 0.2% on average.** Improvements have to come from what the
   solver finds, not from how long it searches: the B start (experiment 05), B-specific trust
   (trusted warm-up, trust-guided lift directions). B_3 is the instance with the most to gain.
4. **The C_3 outliers are closed.** None in 20 course-runner probes or any other run on a quiet
   machine. Timing runs should be started from Windows Terminal on a quiet machine
   (`confirmation.cmd`).

**When speed would help.** On the 9 public instances the current solver gains nothing from speed.
It would gain under any of these circumstances:

- **A new stage needs time.** The 5 s recipe already finishes what it does. A stage that does not fit
  in 5 s (the B trusted warm-up, a second B start, more lift attempts) would need the room. The stage
  is what pays then; speed only makes it fit.
- **Hidden instances are larger or harder.** Ours converge early: at ×4 the 5 s recipe returns at a
  median 11.9 s of 20 s. A larger problem acts like a slower machine, and at ×0.5 the 5 s solver
  loses up to 1.9% (C_1) and 1.0% (C_3).
- **The grading machine is about 2× slower.** 25% slower costs at most 0.3%; 2× slower costs up to
  1.9%. The grader's hardware is unknown.
- **Hidden B instances behave like B_3.** B_3 is the only instance that gains steadily with speed
  (+0.6–0.8% at ×2–4) and has the largest 5 s → 20 s gap (1.2–1.7%). Only a large speed-up (×2 or
  more) helps there; ×1.25 does not.
- **Runs are cut off by their deadline under load.** In the first run GNC ended at 1.4–2.1 s against
  its 2.75 s deadline, and 2 C_3 runs under background load ended 35–58% worse. A faster GNC adds
  margin. On a quiet machine this did not happen in 60 C_3 runs.

**Next.** The next branch builds synthetic data to test the second and third circumstances: run the
reviewed 5 s solver on larger synthetic instances (and at ×0.5) and measure its 5 s → 20 s gap. If
the gap stays under about 0.5%, speed work stays shelved. If it grows with size, a speed-up becomes
worth its cost, starting with sparse-structure reuse in weighted LM.

Limits: one machine; in-process emulation speeds every stage up equally, while a real speed-up is uneven.
