# Held-out warm-up evaluation

The development results archived in `eb65390` cover B_1, C_1, and D_1. This evaluation uses B_2, B_3, C_2, C_3, D_2, and D_3, with all solver parameters frozen at `eb653900f5e2c7267e1bdba590696ccb57cebe7d`. The three arms use the reviewed initialization, GNC, polishing, and lifting. They differ in the weight rule of the five-iteration LM warm-up. Trusted squared uses fixed graph trust weights, and ordinary Huber uses the course Huber weights. [Development report](../trust-early-f8232d3/REPORT.md)

The official runner scheduled 108 calls on logical CPU 2 with one numerical-library thread and seed 0. Three rotations give each arm each execution position once per instance and budget. [Plan](plan.csv) · [Raw results](course.csv) · [Environment](environment.txt)

## Recommended warm-up policy

- **5 seconds.** Use trusted squared warm-up. It won 23 of 33 pairs against the reviewed solver across development and held-out instances, with a combined equal-instance median gain of 0.081%. The held-out gain was modest at 0.007%, within the course tie tolerance, and the six held-out instance medians split three positive and three negative. Trusted squared won 14 of 18 held-out pairs against ordinary Huber. This is a small general advantage in the combined evidence.
- **20 seconds.** Keep the reviewed ordinary squared warm-up. Trusted squared split the held-out comparisons 9/0/9 and gained 0.125% at the held-out median. It lost ground on development and had a combined median decline of 0.126%. The B_2 median decline of 1.463% occurred with losses in all three repetitions. Ordinary Huber’s positive development median reversed on held-out cases, where it lost 14 of 18 pairs and declined by 0.164% at the median.

Each recommendation applies to all Huber instances at its budget. [Budget summaries](paired-by-budget.csv)

## Paired analysis

Pairs match the instance, budget, and repetition. A paired gain is 100 times the objective reduction divided by the control objective. Positive values favor the candidate. Wins, ties, and losses use the course’s 0.01% relative tie tolerance. The per-instance median and full range describe variability across the three held-out repetitions. The budget-level comparison gives each instance equal weight by taking the median of the instance medians. The archive also includes pooled medians and counts every scheduled pair. [Paired trials](paired-trials.csv) · [Per-instance gains and counts](paired-per-case.csv) · [Budget summaries](paired-by-budget.csv)

### Development and held-out results

Each budget has 15 development pairs, 18 held-out pairs, and 33 combined pairs per comparison. The gain columns use the equal-instance median. Trusted squared generally beat Huber directly, with the clearest held-out advantage at 5 seconds. Ordinary Huber lost its development advantage against the reviewed solver at both budgets.

| Dataset | Budget | Trusted vs. reviewed W/T/L | Gain | Huber vs. reviewed W/T/L | Gain | Trusted vs. Huber W/T/L | Gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Development | 5 s | 13/0/2 | +0.418% | 12/0/3 | +0.172% | 9/2/4 | +0.398% |
| Development | 20 s | 5/0/10 | −0.126% | 8/0/7 | +0.049% | 6/0/9 | −0.065% |
| Held out | 5 s | 10/1/7 | +0.007% | 3/0/15 | −0.304% | 14/1/3 | +0.365% |
| Held out | 20 s | 9/0/9 | +0.125% | 4/0/14 | −0.164% | 13/0/5 | +0.350% |
| Combined | 5 s | 23/1/9 | +0.081% | 15/0/18 | −0.219% | 23/3/7 | +0.398% |
| Combined | 20 s | 14/0/19 | −0.126% | 12/0/21 | −0.101% | 19/0/14 | +0.222% |

### Per-instance gains and variability

The gain cells show the median and full range of the three paired gains. [Absolute objectives and runtimes by instance](per-case.csv)

| Instance | Budget | Trusted vs. reviewed median [min, max] | W/T/L | Huber vs. reviewed median [min, max] | W/T/L | Trusted vs. Huber median [min, max] | W/T/L |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B_2 | 5 s | +0.702% [+0.281%, +0.882%] | 3/0/0 | −0.530% [−1.227%, +0.181%] | 1/0/2 | +1.404% [+0.522%, +1.490%] | 3/0/0 |
| B_2 | 20 s | −1.463% [−1.893%, −1.210%] | 0/0/3 | −0.864% [−1.807%, −0.457%] | 0/0/3 | −0.594% [−0.749%, −0.085%] | 0/0/3 |
| B_3 | 5 s | +1.441% [+0.799%, +1.533%] | 3/0/0 | −0.027% [−1.134%, +0.284%] | 1/0/2 | +1.252% [+0.826%, +2.546%] | 3/0/0 |
| B_3 | 20 s | +0.651% [+0.568%, +0.652%] | 3/0/0 | +0.174% [+0.173%, +0.223%] | 3/0/0 | +0.478% [+0.346%, +0.478%] | 3/0/0 |
| C_2 | 5 s | −0.066% [−0.078%, +0.092%] | 1/0/2 | −0.219% [−0.305%, +0.041%] | 1/0/2 | +0.153% [−0.119%, +0.396%] | 2/0/1 |
| C_2 | 20 s | +0.531% [+0.513%, +0.532%] | 3/0/0 | −0.101% [−0.121%, −0.072%] | 0/0/3 | +0.631% [+0.603%, +0.632%] | 3/0/0 |
| C_3 | 5 s | +0.081% [−0.003%, +0.111%] | 2/1/0 | −0.417% [−0.479%, −0.112%] | 0/0/3 | +0.526% [+0.109%, +0.557%] | 3/0/0 |
| C_3 | 20 s | −0.183% [−0.183%, −0.182%] | 0/0/3 | −0.405% [−0.608%, −0.282%] | 0/0/3 | +0.222% [+0.099%, +0.422%] | 3/0/0 |
| D_2 | 5 s | −0.120% [−0.136%, −0.041%] | 0/0/3 | −0.342% [−0.499%, −0.124%] | 0/0/3 | +0.205% [+0.004%, +0.456%] | 2/1/0 |
| D_2 | 20 s | +0.434% [+0.434%, +0.434%] | 3/0/0 | −0.064% [−0.064%, −0.064%] | 0/0/3 | +0.498% [+0.498%, +0.498%] | 3/0/0 |
| D_3 | 5 s | −0.303% [−0.548%, +0.016%] | 1/0/2 | −0.267% [−0.368%, −0.221%] | 0/0/3 | −0.082% [−0.281%, +0.383%] | 1/0/2 |
| D_3 | 20 s | −0.260% [−0.388%, −0.229%] | 0/0/3 | −0.227% [−0.483%, +0.030%] | 1/0/2 | −0.161% [−0.290%, +0.253%] | 1/0/2 |

## Runtime, feasibility, and deadline compliance

All 108 returns had valid scores, zero raw constraint violation, and on-time completion. The longest 5-second call took 4.226 seconds, leaving 0.774 seconds of headroom. The longest 20-second call took 16.980 seconds, leaving 3.020 seconds. The table shows seconds across the 18 calls per arm and budget. [Resource summaries](resources.csv)

| Arm | 5 s median [min, max] | 20 s median [min, max] |
| --- | ---: | ---: |
| Reviewed | 4.160 [3.785, 4.226] | 16.434 [9.953, 16.980] |
| Trusted squared | 4.222 [3.787, 4.226] | 15.717 [10.108, 16.980] |
| Ordinary Huber | 4.224 [3.943, 4.226] | 16.967 [12.196, 16.980] |

The terminal stopped after 94 recorded calls. The last 14 resumed at the next planned position on CPU 2 at the same revision. The merged CSV preserves the full planned order. C_3’s third 20-second block spans the interruption. Omitting that block from the analysis gives the same displayed equal-instance medians against the reviewed solver, both on held-out cases and across all nine instances. [Initial segment](segments/initial.csv) · [Resumed segment](segments/resumed.csv) · [Course log](course.log)

## Reproduce

Run from the archive checkout with the pinned dependencies. The detached worktree uses the measured revision. `analyze_heldout.py` reads the prior development archive from the repository root and can regenerate the summaries directly from the archived held-out results.

```bash
set -euo pipefail
repo=$(pwd)
archive="$repo/docs/benchmarks/warmup-heldout-eb65390"
scratch=$(mktemp -d)
trial_python=${TRUST_TRIAL_PYTHON:-"$repo/.venv/bin/python"}
trial_cpu=${TRUST_TRIAL_CPU:-2}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1

(cd "$archive" && sha256sum -c SHA256SUMS)
"$trial_python" -B "$archive/analyze_heldout.py" "$archive" --output "$scratch/recomputed"

git worktree add --detach "$scratch/solver" eb65390
mkdir "$scratch/pass"
(
    cd "$scratch/solver"
    "$trial_python" -B "$archive/run.py" plan > "$scratch/pass/plan.csv"
    cmp "$archive/plan.csv" "$scratch/pass/plan.csv"
    taskset -c "$trial_cpu" "$trial_python" -B "$archive/run.py" course --output "$scratch/pass/course.csv"
    "$trial_python" -B "$archive/analyze_heldout.py" "$scratch/pass"
)
```

For an interrupted pass, supply the completed CSV as `--resume-after` and a fresh result path as `--output`. The runner checks the prefix before scheduling the remaining calls. Preserve the first header when combining the two CSVs for analysis.
