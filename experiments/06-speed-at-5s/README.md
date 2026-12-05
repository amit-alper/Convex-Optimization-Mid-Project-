# 06 Speed at 5 s: would a faster solver pay off?

**Question.** Experiment 05 showed that more time barely helps at 20 s: lifting stalls on its own.
Would speed help at the 5 s budget, where the lift gets only 1.5 s? Before anyone writes speed-up
code (sparse-structure reuse, an LU solve, JAX), measure what an N× faster solver would gain.
- The gain at ×1.25 (the realistic NumPy/SciPy speed-up) is about 0.5% or more on a family: the speed work pays; start with
  the sparse-structure reuse in weighted LM (`experiments/optimization_performance`, priority 1).
- Only ×2 or more helps: a speed-up must be large (compiled kernels), and its cost (JIT compilation in a
  fresh 5 s process, a new dependency) has to be weighed against that gain.
- Nothing helps even at ×4: skip speed work and spend the effort on the start (B).

**Setup.** Branch `experiments/headroom-5s-speed`, started from `experiments/headroom-extended-time`
at `a3c1338`. Nothing graded changes. Runs are in-process with one BLAS thread, on the 9 Huber
instances (B, C, D × `_1` to `_3`).

**How a speed-up is emulated.** A solver N times faster does N times the work in the same wall time.
`speedup.run_scaled` runs the reviewed 5 s recipe (`solvers/gnc_v5_lbfgsb_short_lifting.py`) with
every time setting multiplied by N: the budget (5 s), the lift escape (1.5 s), and its curvature cap
(0.1 s). All stage shares are fractions of the budget, so they scale with it. Only reserves of 5–15 ms
stay fixed. N = 1 is the reviewed 5 s solver exactly. A check on B_1 and D_1: the emulated
path at N = 1 matched the reviewed solver to within 0.1–0.2%, less than the spread between repeats of
either one (0.9% on B_1, 0.2% on D_1).

The emulation assumes every part speeds up equally. A real speed-up is uneven, so read N as the
overall factor Liam's profile estimates (1.12–1.28× at 5 s for sparse-structure reuse).

## Part speedup

**Process.** For each instance, 5 repeats of N = 1, 1.25, 1.5, 2, 4 (order reversed every other
repeat against drift). Gain = % lower median objective than the reviewed 5 s solver (N = 1). The gap
is measured against the reviewed 20 s solver: the median of its 5 seeds in experiment 05
(`results/05-headroom/tables/breadth.csv`).

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/06-speed-at-5s/run.py   # about 30 minutes
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/06-speed-at-5s/run.py --instances B_1 --factors 1 2 --repeats 2
python -B experiments/06-speed-at-5s/run.py --plot-only
```

**Outputs** in `results/06-speed-at-5s/`:

| File | Made by |
|---|---|
| `tables/speedup.csv` | one row per run: factor, repeat, objective, seconds, lift status |
| `tables/speedup-summary.csv` | per instance and factor: median objective, gain, share of the 5 s → 20 s gap closed |
| `tables/speedup.md` | the same as a table |
| `figures/speedup.png` | gain over the reviewed 5 s against N, one line per instance |

## Result

Run on 2026-12-05 (Windows, Intel Core 5 320, one BLAS thread): 225 runs, 9 instances × 5 factors ×
5 repeats, about 15 minutes (`tables/speedup.md`). Gains are medians over the 5 repeats.

| Instance | 5 s → 20 s gap | ×1.25 | ×1.5 | ×2 | ×4 | ×4 returns at |
|---|---|---|---|---|---|---|
| B_1 | −0.24% | +0.12% | −0.30% | −0.45% | −0.09% | 6.8 s |
| B_2 | −0.16% | +0.16% | +0.10% | −0.00% | −0.37% | 7.0 s |
| B_3 | +0.79% | −0.26% | −0.17% | −0.20% | +0.11% | 7.0 s |
| C_1 | −0.04% | −0.11% | −0.22% | −0.09% | −0.12% | 8.8 s |
| C_2 | +0.41% | −0.20% | −0.01% | −0.02% | +0.02% | 7.8 s |
| C_3 | +0.68% | −0.23% | +0.12% | +0.31% | +0.50% | 16.5 s |
| D_1 | +0.16% | +0.06% | +0.12% | +0.27% | +0.08% | 12.0 s |
| D_2 | +0.11% | +0.02% | +0.12% | +0.02% | −0.05% | 4.4 s |
| D_3 | +0.37% | −0.07% | +0.12% | +0.13% | −0.11% | 8.9 s |

"5 s → 20 s gap" = how much lower the reviewed 20 s median (experiment 05) is than the reviewed 5 s
median; negative means the 5 s solver is already better. The 5 s solver varies by 0.1–1.1% between
repeats on the same instance.

- **The 5 s solver is already as good as the 20 s solver.** The gap is −0.24% to +0.79% (median +0.16%),
  at the level of run-to-run noise. The old 2.3% / 1.3% / 0.9% gaps (B_1 / C_1 / D_1, Liam's profile)
  predate the short lift at 5 s.
- **More speed buys nothing consistent.** At the realistic ×1.25, gains are −0.26% to +0.16%. Even at
  ×4 they are −0.37% to +0.50%, with no trend in N. Only C_3 rises steadily (+0.50% at ×4), and its 5 s
  runs are the noisiest.
- **The 5 s recipe stops on its own.** With 4× the time (a 20 s budget) it returns at a median 7.8 s
  of its 17 s: GNC, the polish and one lift converge, and the extra time goes unused.

**Rare bad 5 s runs on C_3.** 2 of the 5 reviewed 5 s runs (N = 1) on C_3 ended 35% and 58% worse
(1.905e-05 and 2.228e-05 against about 1.40e-05), both with an "improved" lift. 18 later C_3 runs,
including two replays of the same run order, were all normal (1.400–1.408e-05), so the cause is not
found. Replays show the end of GNC drifting between 1.4 and 2.1 s against the 2.75 s upstream
deadline. A run slowed at the wrong moment may be cut off in a bad basin that the 1.5 s lift cannot
leave, but this is not confirmed. No other instance had such a run (0 of the other 40 reviewed 5 s runs).
The 2 runs raise C_3's median at N = 1 by about 0.2%, so C_3's gap and gains above are overstated by that much.

## Conclusion

1. **Do not pursue speed-ups (sparse reuse, LU, JAX) for the objective.** At 20 s lifting stalls
   (experiment 05), and at 5 s the solver already matches the 20 s result, so even 4× the speed gains
   nothing beyond noise. Speed work is worth it only to make room for a new stage that needs time.
2. **The extra 15 s at 20 s buy about 0.2% on average.** Improvements have to come from what the
   solver finds, not from how long it searches: the B start (experiment 05), B-specific trust
   (trusted warm-up, trust-guided lift directions).
3. **Check the C_3 outliers in the course runner.** Even 1 bad run in 20 at a 35–58% loss would cost
   more than every tuning gain so far. Run the reviewed 5 s solver about 20 times on C_3 through
   `run_in_course_runner`, saving the stage log of each run. If a bad run appears, its log shows which
   stage went wrong, and the fix follows from that.

Limits: in-process runs on one machine; the emulation speeds every stage up equally.
