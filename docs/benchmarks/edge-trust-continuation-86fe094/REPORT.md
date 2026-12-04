# Edge-trust continuation benchmark

Edge-trust continuation beat ordinary L-BFGS-B in all 12 B_1 and C_1 comparisons and tied all six D_1 comparisons. Dimension lifting beat both other arms in every matched group. The comparison uses the course's 0.01% tie tolerance. [Per-repeat objectives and gains](paired-results.csv)

The run used a clean checkout of `86fe0948ac31111e714b09652456b3e107b6bda1` on logical CPU 2 with one numerical-library thread. Each of the 18 groups used one shared upstream incumbent and the same escape budget for its three sequential arms. Three repeats rotated the arm order. Every short group received 1.5 s of escape time and every long group received 10 s. The corresponding course limits are 5 s and 20 s. [Execution plan](plan.csv) · [Environment](environment.json) · [Run log](run.log)

## Final official objectives

Each entry is the median of three repeats. Lower objectives are better. [Raw trials](trials.csv)

| Instance | Escape window | Incumbent | Ordinary L-BFGS-B | Edge trust | Dimension lifting |
| --- | ---: | ---: | ---: | ---: | ---: |
| B_1 | 1.5 s | 3.7321188827e-06 | 3.7321188827e-06 | 3.7103132690e-06 | 3.6273155473e-06 |
| B_1 | 10 s | 3.7289330102e-06 | 3.7289330102e-06 | 3.7054536421e-06 | 3.6347203731e-06 |
| C_1 | 1.5 s | 1.2793665783e-05 | 1.2793040127e-05 | 1.2748874036e-05 | 1.2705332994e-05 |
| C_1 | 10 s | 1.2795672159e-05 | 1.2795672159e-05 | 1.2751813847e-05 | 1.2626542206e-05 |
| D_1 | 1.5 s | 4.3124454163e-05 | 4.3124454163e-05 | 4.3124454163e-05 | 4.2741463197e-05 |
| D_1 | 10 s | 4.3124506080e-05 | 4.3124506080e-05 | 4.3124506080e-05 | 4.2728318710e-05 |

## Incremental gains

Compute the percentage reduction within each repeat before taking the median. Positive values mean a lower objective than the named comparator. The paired table preserves full precision. [Per-repeat objectives and gains](paired-results.csv)

| Instance | Escape window | Ordinary vs incumbent | Trust vs incumbent | Lift vs incumbent | Trust vs ordinary | Trust vs lift | Lift vs ordinary |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B_1 | 1.5 s | +0.0000% | +0.5843% | +2.8081% | +0.5843% | −2.2853% | +2.8081% |
| B_1 | 10 s | +0.0000% | +0.6297% | +2.5265% | +0.6297% | −1.9460% | +2.5265% |
| C_1 | 1.5 s | +0.0049% | +0.3501% | +0.6904% | +0.3452% | −0.3427% | +0.6856% |
| C_1 | 10 s | +0.0000% | +0.3428% | +1.3218% | +0.3428% | −0.9921% | +1.3218% |
| D_1 | 1.5 s | +0.0000% | +0.0000% | +0.8867% | +0.0000% | −0.8946% | +0.8867% |
| D_1 | 10 s | +0.0000% | +0.0000% | +0.9187% | +0.0000% | −0.9272% | +0.9187% |

Both weighted stage endpoints had higher official scores than the incumbent in all 18 trust trials. All 12 trust improvements came from the α = 0 stage. The six D_1 trust trials retained their shared incumbents. [Stage objectives and stop reasons](stages.jsonl)

## Stage runtimes

Times are medians in seconds. Each total measures the escape arm from dispatch through return. The upstream column includes producing and validating the common incumbent. Ordinary polish measures the portion of its escape between setup and final validation, including wrapper bookkeeping. [All stage runtimes](stage-runtimes.csv)

| Instance | Escape window | Upstream | Ordinary total | Ordinary polish | Trust total | Lift total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B_1 | 1.5 s | 2.746 | 0.012 | 0.010 | 1.241 | 1.481 |
| B_1 | 10 s | 4.818 | 0.012 | 0.009 | 4.036 | 9.560 |
| C_1 | 1.5 s | 2.745 | 0.935 | 0.931 | 1.479 | 1.480 |
| C_1 | 10 s | 6.266 | 0.020 | 0.016 | 4.995 | 7.522 |
| D_1 | 1.5 s | 2.594 | 0.012 | 0.009 | 1.108 | 1.481 |
| D_1 | 10 s | 3.765 | 0.012 | 0.009 | 2.765 | 3.274 |

The trust timer includes graph scoring and weight checks. Each α stage includes model setup, optimization, and its own validation. The validation column reports the time already included in those stages. [Raw stage timings](stages.jsonl)

| Instance | Escape window | Graph trust | α = 1 | α = 0.5 | α = 0 | Validation total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B_1 | 1.5 s | 0.0153 | 0.1895 | 0.2249 | 0.8104 | 0.0026 |
| B_1 | 10 s | 0.0144 | 1.4647 | 0.7802 | 1.7762 | 0.0026 |
| C_1 | 1.5 s | 0.0207 | 0.1845 | 0.2258 | 1.0473 | 0.0038 |
| C_1 | 10 s | 0.0205 | 1.4593 | 1.4400 | 2.0760 | 0.0039 |
| D_1 | 1.5 s | 0.0145 | 0.1906 | 0.2244 | 0.6777 | 0.0025 |
| D_1 | 10 s | 0.0138 | 1.0453 | 0.6254 | 1.0853 | 0.0025 |

Dimension lifting used one lift followed by the reviewed height continuation. The setup time and full-precision stage timings are recorded for each trial. [All stage runtimes](stage-runtimes.csv)

| Instance | Escape window | Curvature | Bounded 3D | h/2 | h/8 | Planar recovery | Final validation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B_1 | 1.5 s | 0.0297 | 0.6490 | 0.1560 | 0.1604 | 0.4828 | 0.0008 |
| B_1 | 10 s | 0.0299 | 6.4638 | 0.6925 | 0.6971 | 1.6737 | 0.0009 |
| C_1 | 1.5 s | 0.0483 | 0.6400 | 0.1543 | 0.1585 | 0.4764 | 0.0013 |
| C_1 | 10 s | 0.0468 | 3.1842 | 1.3162 | 1.3787 | 1.5924 | 0.0013 |
| D_1 | 1.5 s | 0.0286 | 0.6486 | 0.1552 | 0.1600 | 0.4830 | 0.0008 |
| D_1 | 10 s | 0.0290 | 1.0654 | 0.7551 | 0.7398 | 0.6818 | 0.0008 |

## Feasibility and deadline compliance

All 18 incumbents and all 54 returned layouts had zero raw constraint violation, and rescoring reproduced every recorded official objective exactly. Every group was eligible, every arm finished within its escape window, and all 54 trust stages validated within their stage cutoffs. The tightest escape margin was 18.123 ms. The tightest margins for the measured upstream time plus the escape runtime were 22.798 ms to the internal deadline and 772.798 ms to the course limit. [Validation output](validation.txt) · [Saved coordinates](positions/)

## Reproduce

Use a clean checkout of `86fe094` and install the pinned dependencies in `.venv`. Run from the repository root. Set `POLISH_CPU` to an available logical CPU if CPU 2 is unavailable. [Benchmark code and protocol](../../../experiments/edge_trust_continuation/README.md)

```bash
source experiments/lbfgsb_polish/environment.sh
export POLISH_CPU=2
replay=results/edge-trust-continuation-replay
scratch=$(mktemp -d)
run_python -m experiments.edge_trust_continuation.benchmark \
  --only B_1 C_1 D_1 --run both --repeats 3 --plan > "$scratch/plan.csv"
run_python -m experiments.edge_trust_continuation.benchmark "$replay" \
  --only B_1 C_1 D_1 --run both --repeats 3
cp -- "$scratch/plan.csv" "$replay/plan.csv"
```

Recheck the saved results from the checkout containing this archive. The analysis regenerates both derived CSVs and the validation output from the saved positions, trial results, and stage reports. [Analysis script](analyze.py)

```bash
source experiments/lbfgsb_polish/environment.sh
archive=docs/benchmarks/edge-trust-continuation-86fe094
scratch=$(mktemp -d)
(cd "$archive" && sha256sum --check SHA256SUMS)
run_python "$archive/analyze.py" "$archive" "$scratch/derived" > "$scratch/validation.txt"
cmp "$archive/paired-results.csv" "$scratch/derived/paired-results.csv"
cmp "$archive/stage-runtimes.csv" "$scratch/derived/stage-runtimes.csv"
cmp "$archive/validation.txt" "$scratch/validation.txt"
```
