# Edge-trust continuation

The escape starts from a feasible planar incumbent produced by the existing GNC and L-BFGS-B recipe. Compute `t` once with the teammate's graph-only `edge_trust(param)`, which uses measured distances and graph structure. The temporary objective is the mean of `t[e]**alpha * rho(r[e](X))` over all edges. It uses the original coordinates, sensor box, anchors, and loss function. Each stage starts a fresh L-BFGS-B solve and takes its starting coordinates from the last stage endpoint that finished validation in time.

| Alpha | Share of available escape window | Cumulative cutoff |
| --- | ---: | ---: |
| 1.0 | 15% | 15% |
| 0.5 | 15% | 30% |
| 0.0 | 70% | 100% |

Cutoffs are measured from the start of the escape budget. Trust computation and model setup use that clock, and time left after early convergence flows to the next stage. Each stage reserves 15 ms for checking its endpoint. If validation misses the cutoff, the next stage starts from the previous validated coordinates. The alpha-zero solve uses the exact unweighted course objective.

The weighted L-BFGS-B calls track their own best points under their respective surrogate losses. After each stage, check raw planar feasibility and score its best endpoint on the course objective. A validated endpoint can warm-start the next stage even when its course score is higher than the incumbent's. Only a strictly better official score that finishes validation before the cutoff updates the retained incumbent. Late scores, invalid trust, and optimizer errors leave previous improvements available. Stage deadlines are checked between operations. A single graph computation or numerical-library call can overrun its time, and that elapsed time is recorded.

## Matched protocol

Run continued ordinary L-BFGS-B, edge-trust continuation, and the existing single dimension lift with gradual recovery on B_1, C_1, and D_1. For each instance, budget, and repeat, validate one captured upstream incumbent and give all three arms copies of it, with the same seed and escape window. Each arm runs sequentially on its own clock. Three repeats rotate the arm order.

| Run | Upstream recipe | Shared escape window | Planar L-BFGS-B evaluator |
| --- | --- | --- | --- |
| Short | Reviewed 5 s recipe with the 1.5 s reservation | Up to 1.5 s, ending by the 4.25 s internal deadline | Fused |
| Long | Reviewed 20 s upstream recipe | Up to 10 s, ending by the 17 s internal deadline | Separate objective and gradient |

Upstream validation counts toward the shared handoff time. The benchmark decides eligibility for the whole group at that handoff. A window of at least 15 ms for the short case or 2 s for the long case admits all three arms. Each arm sets an absolute deadline from its own start and the common window duration. Dispatch, random seed reset, escape setup, trust computation, and candidate validation all use that clock. The experiment keeps the existing short and long lifting allocations and uses one lift per comparison.

## Reproduce

Run from the repository root with the pinned dependencies in `.venv`. The environment script sets one thread per numerical library and pins the process to `POLISH_CPU`. Set that variable to an available logical CPU if CPU 2 is unavailable.

```bash
source experiments/lbfgsb_polish/environment.sh
run_python -m unittest discover -s tests -p 'test_edge_trust*.py' -v
run_python -m experiments.edge_trust_continuation.benchmark --plan
```

After approval to measure, run the matched experiment with a new output directory.

```bash
run_python -m experiments.edge_trust_continuation.benchmark results/edge-trust-continuation \
  --only B_1 C_1 D_1 --run both --repeats 3
```

`trials.csv` records the common cap, actual escape window, group eligibility, on-time flag, and official incumbent and retained scores. Compare objectives within each `(instance, run, repeat)` group where the arms were eligible and returned within the window. `stages.jsonl` records trust and lifting diagnostics with separate surrogate and official scores. Each `positions/*.npz` contains the shared `incumbent` and the three method endpoints keyed by method name.
