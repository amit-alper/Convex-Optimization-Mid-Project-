# Repeated lifting at 20 seconds

The opt-in entry point is `solvers/final/repeated_lifting.py`. It delegates the first attempt to the reviewed integration from `33d13e4`. It permits one more attempt only when the first accepted a better feasible planar point and at least 2 seconds remain on the original internal clock. The second call uses that retained point and builds and verifies a fresh height Hessian. Each call uses the existing 10-second cap, 15 ms validation reserve and gradual recovery schedule. The repeated solver returns the best on-time official planar score.

**Matched benchmark.** The runner prepares three pairs on each of D_1 and D_2 at seed 0. Within each pair it runs the reviewed first lift once. The single arm returns that point at the handoff. The repeated arm starts from the same coordinates on the same live budget, charging the full upstream and first-lift elapsed time to both. The single arm has no further optimizer work. Both arms use the official 20-second limit and the same 17-second internal deadline. Course feasibility and score checks on the saved results occur outside the recorded runtimes, after the reviewed attempt's own timed validation.

- `trials.csv` records the shared handoff, final course objective, incremental percentage gain from the first result, runtime, remaining time, both deadline checks and the second-attempt outcome. Material gains exceed the course's 0.01% relative tolerance.
- `attempts.csv` records both attempts' setup, curvature, 3D solve, recovery and validation timings, the verified mode and evaluation counts reported by the reviewed lift, and stage stopping reasons. Blank stage fields indicate work that did not occur.
- Each pair's NPZ stores the exact single-lift incumbent used by the repeat arm and the retained repeated result.

## Pilot on D_1 and D_2

All 97 tests passed before the benchmark. The pilot ran from `219a9f0` on logical CPU 2 with one math-library thread. The expansion criterion was a gain above 0.01% in at least two of three pairs on either pilot instance. Both instances exceeded that threshold in all three pairs.

| Instance | Single objective | Repeated objective | Incremental gain | Single / repeated total runtime (s) | Second-attempt time (s) | Second stop |
|---|---:|---:|---:|---:|---:|---|
| D_1 | 4.272831871e-5 | 4.265487577e-5 | 0.17188% in all three | 7.829–8.426 / 11.734–12.313 | 3.833–3.905 | Improved in all three |
| D_2 | 3.671571903e-5 | 3.667231922e-5 | 0.11820% in all three | 7.976–8.055 / 11.083–11.333 | 3.107–3.318 | Improved in all three |

The second lift verified three negative modes and converged to the projected-gradient tolerance in all six pilot pairs. The retained coordinates passed the course constraints and checks, with at least 4.687 s left on the internal clock in both arms.

## All nine public Huber instances

The pilot qualified for expansion, so the same three-pair procedure ran on the remaining seven instances on the same pinned CPU. Only the benchmark's instance selection changed.

| Instance | Incremental gain by pair (%) | Single / repeated total runtime (s) | Time left at handoff (s) | End of the second attempt |
|---|---:|---:|---:|---|
| B_1 | 0 / 0.76711 / 0.72475 | 14.712–15.049 / 15.049–16.981 | 1.951–2.288 | Two improvements, one insufficient time |
| B_2 | 0.37897 / 0.38367 / 0.35498 | 13.025–13.120 / 16.977–16.981 | 3.880–3.975 | Three improvements |
| B_3 | 0.89135 / 0.89946 / 0.89135 | 11.012–11.146 / 16.225–16.450 | 5.854–5.988 | Three improvements |
| C_1 | 0 / 0 / 0 | 14.177–14.252 / 16.977–16.981 | 2.748–2.823 | Retained the first incumbent in all three |
| C_2 | 0.37478 / 0.46632 / 0.38987 | 12.148–12.320 / 16.651–16.980 | 4.680–4.852 | Three improvements |
| C_3 | 0 / 0 / 0 | 15.268–15.407 / 15.268–15.407 | 1.593–1.732 | Insufficient time in all three |
| D_1 | 0.17188 / 0.17188 / 0.17188 | 7.829–8.426 / 11.734–12.313 | 8.574–9.171 | Three improvements |
| D_2 | 0.11820 / 0.11820 / 0.11820 | 7.976–8.055 / 11.083–11.333 | 8.945–9.024 | Three improvements |
| D_3 | 0.04466 / 0.07429 / 0.03834 | 14.009–14.778 / 16.980 | 2.222–2.991 | Three improvements |

The second lift yielded **20 material improvements in 27 pairs**, including 20 of the 23 pairs that attempted it. Seven instances improved in at least two of three pairs. Four pairs skipped the second attempt because less than 2 s remained. C_1 spent 2.725–2.801 s on each second attempt and returned its original first-lift coordinates every time. B_3 showed the largest gains at 0.891–0.899%, using 5.212–5.305 s for the second attempt.

The second attempts that ran verified three fresh negative modes each. The 3D solver reached its projected-gradient tolerance 14 times and its allocated 3D cutoff nine times. Six of the nine cutoff cases still improved after gradual planar recovery. Second attempts took 2.202–5.305 s, with a median of 3.833 s.

| Second-attempt phase | Wall time range (s) | Median (s) |
|---|---:|---:|
| Curvature and verification | 0.026–0.051 | 0.032 |
| 3D lift and solve | 1.041–2.801 | 1.740 |
| Recovery to `h/2` | 0.148–0.657 | 0.357 |
| Recovery to `h/8` | 0.154–1.060 | 0.362 |
| Zero-height polish | 0.459–1.321 | 0.857 |
| Final validation | 0.001–0.002 | 0.001 |

All 54 returned points passed the course feasibility and scoring checks and finished within the 17 s internal and 20 s official deadlines. The longest repeated run took 16.981 s. Every tie preserved the exact first-lift coordinates. Raw measurements and saved coordinates are local in `results/repeated-lifting-219a9f0/pilot/` and `results/repeated-lifting-219a9f0/extension/`.

## Reproduce

Use the project environment from this worktree and a fresh output directory. All nine instances use the same settings and eligibility gates. The extension command selects the seven additional cases so the pilot supplies the D_1 and D_2 rows.

```bash
source experiments/polish/lbfgsb_polish/environment.sh
run_python -m unittest discover -s tests -v
run_python -m experiments.lifting.repeated_lifting.benchmark results/repeated-lifting-d1-d2
run_python -m experiments.lifting.repeated_lifting.benchmark results/repeated-lifting-extension \
  --only B_1 B_2 B_3 C_1 C_2 C_3 D_3
```

If the project virtual environment lives in another checkout, use `taskset -c "${POLISH_CPU:-2}" /path/to/.venv/bin/python -B` in place of `run_python` after sourcing the environment from this worktree.

The focused tests use tiny synthetic inputs, mocked optimization stages and simulated clocks to cover the gate, fresh-start handoff, caps, late validation, missing curvature and matched timing.
