# Trust-aware initialization follow-up

The pilot supports keeping trust-aware initialization available as a candidate. It produced layouts that behaved differently during warm-up, GNC, and lifting. Its extra setup time was small relative to the changes in downstream runtimes. The differences that persisted under fixed work identify cases where setup time alone cannot account for the outcome.

The original pilot, including the four repeated regressions, was archived in `8d3c605`. That commit also makes the reviewed initializer the default and keeps the candidate explicit. [Archived official pilot](../trust-initializer-5a6102d/REPORT.md)

## What the archived clock shows

- The trust initializer took 19–47 ms longer in the six diagnostic pairs. This is the net difference for the entire initializer, which includes the graph analysis and the changed numerical initialization. With a 60% share of remaining upstream time, a delay of that size alone would reduce the GNC window by about 11–28 ms.
- On B_1 at 5 s, both arms took five warm-up steps and 67 accepted GNC steps. The trust start scored 11.75% better initially, then scored 2.47% worse after the same squared warm-up. Both arms handed off to lifting at about 2.744 s.
- On B_1 at 20 s, the trust initializer took 29 ms longer. Its graded LM and terminal L-BFGS-B took 1.82 s less combined. It reached lifting at 4.756 s compared with 6.419 s and had time for a second lift, which gained a further 0.534% in that trace.
- The start also changed GNC's maximum-residual-based initial `mu`. The rounded value rose from 311 to 1,010 on C_1 and fell from 1,250 to 330 on D_1. At 5 s, C_1's estimated GNC window was 0.925 s for the reviewed arm and 0.886 s for trust. The two arms used different continuation ladders within those windows. [Archived stage traces](../trust-initializer-5a6102d/stages.jsonl)

## What persists under fixed work

The replay regenerated each start on the full graph, froze the solver clock, and used the same five ordinary warm-up iterations. For each archived budget profile it paired the two starts on the reviewed trace's rounded GNC ladder, matched graded LM iteration limits and L-BFGS-B evaluation caps, and offered the same fixed-work lifting attempts. The 20-second B_1 profile gave both arms the chance for a second lift. A second planar replay substituted the trust arm's logged GNC ladder for both starts. The recorded caps and realized work are included in the output. The profiles model work from the two budgets, so the results are diagnostic scores.

Percentages compare trust to reviewed on the full course objective. Lower is better.

| Instance | Pilot budget | Official primary | Official reversed | Fixed work before lifting | Fixed work after lifting |
| --- | ---: | ---: | ---: | ---: | ---: |
| B_1 | 5 s | +0.394% | +0.951% | +1.130% | −0.434% |
| B_1 | 20 s | −0.598% | — | +1.133% | −0.664% |
| C_1 | 5 s | +0.257% | +0.620% | +0.192% | +0.141% |
| C_1 | 20 s | +0.431% | +0.484% | +0.158% | +0.154% |
| D_1 | 5 s | +0.284% | −0.134% | +0.167% | −0.136% |
| D_1 | 20 s | +0.171% | +0.171% | −0.023% | +0.233% |

- **B_1.** The trust start's warm-up used the same five CG solves and scored 2.47% worse. It stayed behind before lifting under both recorded GNC ladders. With matched lift opportunities it finished ahead in both profiles, including the 20-second profile where both arms completed a second lift. The pilot's early handoff helped the trust arm, and the geometry entering lifting also mattered.
- **C_1.** Both official regressions survived common work caps, by 0.141% and 0.154%. Swapping the GNC ladder changed the intermediate objectives, and the trust start had a worse pre-lift score under either ladder in both profiles. In the timed 20-second diagnostic the trust arm had a slight pre-lift lead. The reviewed lift then gained 1.372% compared with 0.973% for trust. The result depends on both the schedule and the trajectory.
- **D_1.** The short outcome changed sign across the official runs, and the fixed-work profile also favored trust after lifting. At 20 seconds the trust start was slightly ahead before lifting on the reviewed ladder and finished 0.233% behind after two lift opportunities. On the trust ladder the pre-lift gap went the other way, +0.114%. The long regression persists after equalizing stage caps and arises partly from the subsequent lift trajectory. [Fixed-work scores and evaluation counts](fixed-work.csv) · [Warm-up scores](warmups.csv) · [Work caps](work-caps.json)

## Best-of-starts at 20 seconds

The solver has 17 s internally on the reviewed 20-second route. Summing the archived calls for the reviewed and pilot trust starts, each followed by the same ordinary warm-up, gives the following planning estimates.

| Instance | Reviewed start + warm-up | Trust start + warm-up | Both | GNC window lost to second start |
| --- | ---: | ---: | ---: | ---: |
| B_1 | 0.193 s | 0.226 s | 0.420 s | 0.136 s |
| C_1 | 1.258 s | 1.296 s | 2.554 s | 0.777 s |
| D_1 | 0.715 s | 0.748 s | 1.463 s | 0.449 s |

The estimated cost of two candidates fits the teammate selector's current 50% cap on these instances. The full trusted-MDS candidate also passes its startup time guard within the nominal first slot of about 4.25 s. Its guard estimates for path and embedding work are 1.38 s on B_1, 3.53 s on C_1, and 1.32 s on D_1. Confirming its actual runtime would require a timed trial.

The warmed score would select the reviewed start on B_1 and C_1 from the original pilot pair. It would select the trust start on D_1, where the long final score regressed. Full trusted MDS warmed to 0.31% better than reviewed on B_1, 55.78% worse on C_1, and 0.94% worse on D_1 in this check. Warm-up scoring can screen a clearly poor candidate, and the D_1 result shows why the selector needs evaluation through lifting. [Warm-up scores](warmups.csv) · [Teammate selector and MDS adapter](../../../solvers/initialization/trusted_starts.py)

## Recommendations

1. Keep the reviewed default and test trust as a **bounded second candidate at 20 seconds**. Evaluate the reviewed start first, preserve its on-time offers, and compare starts after the same ordinary warm-up using the full objective. Run GNC from the chosen warmed point so it pays for warm-up once. Compare both the warmed selection and the final score, particularly on D_1.
2. Use a **separate allocation control** to pair the initializer comparison with the same lift handoff and second-attempt opportunity. For B_1, a 10-second first lift needs to start by about 5 s to leave the current 2-second repeat gate within 17 s if it uses its entire cap. Use that fact to design an ablation of upstream polish versus lift time. Keep the reviewed allocations for the control and assess any changed reservation separately.
3. Remove redundant preparation before spending more on starts. The plain and trust-weighted harmonic starts can share the two-hop samples and the spread model because those depend on the original graph and fixed sampling seed. If selection needs both weights and a mask, compute the graph-only score once and derive both inputs. The B_1 mask left only three free sensors needing degree repair, so a vectorized degree pass can restrict the repair loop while retaining the connectivity test. [Spread implementation](../../../solvers/initialization/rubber_band.py) · [Trust and degree repair](../../../solvers/core/trust.py) · [Measured graph counts](work-caps.json)

## Reproduce the fixed-work comparison

Run from the repository root at this archive tag with the pinned dependencies. The solver and replay inputs are inherited from `8d3c605`. Use a fresh output directory and an available logical CPU.

```bash
source_dir="$PWD/docs/benchmarks/trust-initializer-investigation-8d3c605"
out=$(mktemp -d "$PWD/results/trust-initializer-investigation-replay.XXXXXXXX")
trial_python="$PWD/.venv/bin/python"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
taskset -c 2 "$trial_python" -B "$source_dir/fixed_work.py" "$out"
```

The archive checksum verification passed after export. All 218 Python tests passed. The reviewed, default initializer, and opt-in trial matched the two squared-loss controlled snapshots exactly. The recommendations reflect the evidence available at the time of this follow-up. [Test log](unittest.log) · [Fixed-work replay source](fixed_work.py)

The earlier pass-through checks and their saved plans are included as supporting evidence for the pilot. [Pilot equivalence snapshots](pilot-equivalence/)
