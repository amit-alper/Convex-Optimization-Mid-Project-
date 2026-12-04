# Trust-aware initialization pilot

The primary course pass found one improvement, two ties, and five regressions. Reversed-order repeats confirmed four regressions. B_1 at 20 seconds was the improvement in the primary pass. The pilot failed the planned criterion of avoiding reproducible regressions. The trust initializer is available for explicit trials and defaults to the reviewed start.

The published `origin/feature/team-integration` branch resolved to `5a6102df60051ffe9f67dd8cac120d10b719f3cd` in a fresh clone. Both README Quick Start commands pointed to that branch. The measurement-graph and outlier reports ran successfully on B_1 from the fresh checkout. [Quick Start verification](quick-start-verification.txt)

Both arms used the same combined recipe, reserves, polishers, and lifting policies. The experimental arm changed the planar Huber initializer. The paired runs used seed 0, logical CPU 2, and one thread per numerical library. [Environment](environment.txt)

## Official final objectives

Lower is better. Δ is the trust objective relative to the reviewed objective. The course tie tolerance is 0.01%. Runtimes are seconds from the supplied runner.

| Instance | Limit | Reviewed objective | Trust objective | Δ | Reviewed time | Trust time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A_1 | 5 s | 9.715802159e−7 | 9.715802159e−7 | 0.0000% | 0.029 | 0.031 |
| A_1 | 20 s | 9.715802159e−7 | 9.715802159e−7 | 0.0000% | 0.032 | 0.029 |
| B_1 | 5 s | 3.613990036e−6 | 3.628216953e−6 | +0.3937% | 4.223 | 4.224 |
| B_1 | 20 s | 3.652719159e−6 | 3.630883988e−6 | −0.5978% | 15.884 | 16.980 |
| C_1 | 5 s | 1.267711942e−5 | 1.270975978e−5 | +0.2575% | 4.226 | 4.225 |
| C_1 | 20 s | 1.261974300e−5 | 1.267415465e−5 | +0.4312% | 16.835 | 15.651 |
| D_1 | 5 s | 4.276390827e−5 | 4.288533109e−5 | +0.2839% | 4.224 | 4.222 |
| D_1 | 20 s | 4.265487577e−5 | 4.272790528e−5 | +0.1712% | 13.542 | 14.220 |

All 16 primary returns were feasible and met the course deadline. A_1, the squared-loss control, returned exactly the same objective in both arms at both budgets. [Primary course CSV](course.csv)

## Reversed-order repeats

The five primary regressions were repeated once with the trust arm first. The values below came from the repeated runs. All ten returns were feasible and met the deadline.

| Instance | Limit | Reviewed objective | Trust objective | Δ | Reviewed time | Trust time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B_1 | 5 s | 3.627012467e−6 | 3.661503434e−6 | +0.9509% | 4.224 | 4.223 |
| C_1 | 5 s | 1.265695513e−5 | 1.273541754e−5 | +0.6199% | 4.224 | 4.225 |
| C_1 | 20 s | 1.261316243e−5 | 1.267415463e−5 | +0.4836% | 16.514 | 15.863 |
| D_1 | 5 s | 4.280496378e−5 | 4.274780791e−5 | −0.1335% | 4.226 | 4.224 |
| D_1 | 20 s | 4.265487577e−5 | 4.272790528e−5 | +0.1712% | 14.618 | 14.617 |

D_1 at 5 seconds changed sign on the repeat. B_1 at 5 seconds, C_1 at both budgets, and D_1 at 20 seconds regressed in both orders. [Reverse course CSV](course-reverse.csv) · [Reverse trial schedule](course-reverse-plan.csv)

## Initialization and lifting diagnostics

The stage pass ran separately in reviewed-first order. It used the same solver settings and captured the existing budget logs and lifting reports. All objectives in the table are scored on the full course graph. Each lift gain is the percentage reduction from that attempt's incumbent to its retained planar objective.

| Instance | Limit | Initial objective, reviewed / trust | Δ init | Best upstream objective, reviewed / trust | Reviewed lift 1 / 2 | Trust lift 1 / 2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A_1 | 5 s | 3.42666878e−4 / 3.42666878e−4 | 0.000% | 9.71580216e−7 / 9.71580216e−7 | — / — | — / — |
| A_1 | 20 s | 3.42666878e−4 / 3.42666878e−4 | 0.000% | 9.71580216e−7 / 9.71580216e−7 | — / — | — / — |
| B_1 | 5 s | 1.28281360e−5 / 1.13204396e−5 | −11.753% | 3.73219041e−6 / 3.77539945e−6 | 2.576% / — | 3.019% / — |
| B_1 | 20 s | 1.28281360e−5 / 1.13204396e−5 | −11.753% | 3.72893301e−6 / 3.77653638e−6 | 2.374% / — | 3.272% / 0.534% |
| C_1 | 5 s | 1.42561071e−5 / 1.42569186e−5 | +0.006% | 1.27987954e−5 / 1.28360800e−5 | 1.113% / — | 1.196% / — |
| C_1 | 20 s | 1.42561071e−5 / 1.42569186e−5 | +0.006% | 1.27956722e−5 / 1.27893532e−5 | 1.372% / — | 0.973% / — |
| D_1 | 5 s | 4.79898969e−5 / 4.74866679e−5 | −1.049% | 4.30992611e−5 / 4.30745794e−5 | 0.589% / — | 0.756% / — |
| D_1 | 20 s | 4.79898969e−5 / 4.74866679e−5 | −1.049% | 4.31245061e−5 / 4.31041388e−5 | 0.919% / 0.172% | 0.765% / 0.109% |

- The B_1 masked start cut the initial objective by 11.75%. After the squared warm-up, its objective was 4.94889e−6 versus 4.82968e−6 for the reviewed arm. At 20 seconds, the trust arm entered lifting at 4.756 s versus 6.419 s and had enough time for a second lift. That second attempt cut its retained objective by another 0.534%. The B_1 20-second official improvement is a primary-pass result.
- On C_1 at 20 seconds, the trust arm reached lifting with a slightly lower objective. The reviewed arm then gained 1.372% from lifting versus 0.973% for trust. Both arms finished with insufficient time for a second attempt.
- On D_1 at 20 seconds, the trust-weighted harmonic start cut the initial objective by 1.05%. Both lifts gained more in the reviewed arm. Its final objective was lower in both official execution orders.

The CSV includes the graded objectives after warm-up, GNC, LM, and L-BFGS-B, along with per-attempt lifting statuses and scores. The JSON Lines archive preserves every budget offer, the complete lifting reports, and the paths to the 16 diagnostic position arrays. [Stage objectives](stages.csv) · [Raw diagnostic traces](stages.jsonl) · [Paired summary CSV](paired-results.csv)

## Stage runtimes

Each cell shows reviewed / trust in seconds. The probe measured the existing initializer and recipe call boundaries. Lift durations come from the solver's reports. The total also includes setup, boundary scoring, and dispatch.

| Instance | Limit | Init | Warm-up | GNC | LM polish | L-BFGS-B | Lift 1 | Lift 2 | Diagnostic total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A_1 | 5 s | 0.003 / 0.002 | — / — | — / — | 0.021 / 0.023 | 0.001 / 0.001 | — / — | — / — | 0.026 / 0.027 |
| A_1 | 20 s | 0.002 / 0.002 | — / — | — / — | 0.021 / 0.020 | 0.001 / 0.001 | — / — | — / — | 0.025 / 0.024 |
| B_1 | 5 s | 0.122 / 0.141 | 0.079 / 0.080 | 1.200 / 1.266 | 0.675 / 0.633 | 0.663 / 0.620 | 1.480 / 1.480 | — / — | 4.224 / 4.223 |
| B_1 | 20 s | 0.117 / 0.147 | 0.076 / 0.080 | 1.208 / 1.331 | 3.692 / 2.245 | 1.322 / 0.950 | 9.911 / 9.196 | — / 3.026 | 16.330 / 16.979 |
| C_1 | 5 s | 1.092 / 1.138 | 0.114 / 0.130 | 0.928 / 0.887 | 0.306 / 0.297 | 0.298 / 0.286 | 1.481 / 1.481 | — / — | 4.225 / 4.225 |
| C_1 | 20 s | 1.134 / 1.160 | 0.124 / 0.136 | 2.000 / 2.260 | 4.108 / 2.214 | 1.517 / 1.824 | 8.089 / 9.339 | — / — | 16.978 / 16.938 |
| D_1 | 5 s | 0.629 / 0.667 | 0.074 / 0.085 | 1.183 / 1.027 | 0.430 / 0.484 | 0.423 / 0.477 | 1.479 / 1.480 | — / — | 4.223 / 4.223 |
| D_1 | 20 s | 0.640 / 0.672 | 0.075 / 0.076 | 1.263 / 1.099 | 2.311 / 3.012 | 0.859 / 0.628 | 4.510 / 4.958 | 4.825 / 4.910 | 14.488 / 15.359 |

The trust initializer added 19–46 ms in the Huber diagnostic pairs. The timing CSV also includes lift setup, curvature, bounded 3D optimization, height reduction, planar recovery, and validation. [Stage timing CSV](stages-runtimes.csv)

## Feasibility and deadline compliance

All 42 returns across the primary, reverse, and diagnostic passes had zero raw constraint violation and met their deadline. The smallest official deadline margins were 0.774 s at the 5-second limit and 3.020 s at the 20-second limit. Recomputing the full course objective on each archived diagnostic position array reproduced the diagnostic score. [Validation log](validation.txt)

## Reproduce

Start from the checkout containing this archive. Replay in a separate checkout of `5a6102d` with the pinned Python dependencies. Use one available logical CPU and a new output directory. The support script selects the reverse trials from the new primary course scores.

```bash
set -euo pipefail
repo=$(git rev-parse --show-toplevel)
source_dir="$repo/docs/benchmarks/trust-initializer-5a6102d"
out=$(mktemp -d "$repo/results/trust-initializer-replay.XXXXXXXX")
trial_python=${TRUST_TRIAL_PYTHON:-"$repo/.venv/bin/python"}
trial_cpu=2
replay=$(mktemp -d)
git worktree add --detach "$replay/checkout" 5a6102d
cd "$replay/checkout"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1

taskset -c "$trial_cpu" "$trial_python" -B -m experiments.team_integration.benchmark_initializer course \
    --output "$out/course.csv"
taskset -c "$trial_cpu" "$trial_python" -B "$source_dir/pilot_support.py" course "$out/course-reverse.csv" \
    --regressions-from "$out/course.csv"
taskset -c "$trial_cpu" "$trial_python" -B "$source_dir/pilot_support.py" stages "$out/stages.csv"
"$trial_python" -B "$source_dir/analyze_pilot.py" "$out"
```

The archive includes the [original trial schedule](forward-plan.csv), [primary log](course.log), [reverse log](course-reverse.log), [stage log](stages.log), and [file checksums](SHA256SUMS). Run `sha256sum --check SHA256SUMS` inside this directory to verify the saved files.
