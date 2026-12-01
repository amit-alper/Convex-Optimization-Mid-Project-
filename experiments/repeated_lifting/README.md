# Repeated lifting at 20 seconds

The opt-in entry point is `solvers/gnc_v5_lbfgsb_repeated_lifting.py`. It delegates the first attempt to the reviewed integration from `33d13e4`. It permits one more attempt only when the first accepted a better feasible planar point and at least 2 seconds remain on the original internal clock. The second call uses that retained point and builds and verifies a fresh height Hessian. Each call uses the existing 10-second cap, 15 ms validation reserve and gradual recovery schedule. The repeated solver returns the best on-time official planar score.

**Matched benchmark.** The runner prepares three pairs on each of D_1 and D_2 at seed 0. Within each pair it runs the reviewed first lift once. The single arm returns that point at the handoff. The repeated arm starts from the same coordinates on the same live budget, charging the full upstream and first-lift elapsed time to both. The single arm has no further optimizer work. Both arms use the official 20-second limit and the same 17-second internal deadline. Course feasibility and score checks on the saved results occur outside the recorded runtimes, after the reviewed attempt's own timed validation.

- `trials.csv` records the shared handoff, final course objective, incremental percentage gain from the first result, runtime, remaining time, both deadline checks and the second-attempt outcome. Material gains exceed the course's 0.01% relative tolerance.
- `attempts.csv` records both attempts' setup, curvature, 3D solve, recovery and validation timings, the verified mode and evaluation counts reported by the reviewed lift, and stage stopping reasons. Blank stage fields indicate work that did not occur.
- Each pair's NPZ stores the exact single-lift incumbent used by the repeat arm and the retained repeated result.

The solver and harness are prepared, and no timing results have been collected for this experiment. Run the benchmark sequentially on one CPU after timing-sensitive validation has finished. Use the project environment from this worktree and a fresh output directory.

```bash
source experiments/lbfgsb_polish/environment.sh
run_python -m unittest discover -s tests -p test_repeated_lifting.py -v
run_python -m experiments.repeated_lifting.benchmark results/repeated-lifting-d1-d2
```

If the project virtual environment lives in another checkout, use `taskset -c "${POLISH_CPU:-2}" /path/to/.venv/bin/python -B` in place of `run_python` after sourcing the environment from this worktree.

The focused tests use tiny synthetic inputs, mocked optimization stages and simulated clocks to cover the gate, fresh-start handoff, caps, late validation, missing curvature and matched timing.
