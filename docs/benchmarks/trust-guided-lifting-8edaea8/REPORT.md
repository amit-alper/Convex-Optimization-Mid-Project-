# Trust-guided lifting benchmark

Six unweighted candidates produced lower final planar objectives than the mixed pool in all nine 10-second groups, where both arms verified and scored six candidates. The mixed arm won eight of nine comparisons with six unweighted at 1.5 seconds and selected an unweighted seed in every short trial. Six of the nine short groups had different completed candidate counts between the expanded arms. [Per-repeat comparisons](paired-results.csv)

The benchmark ran the reviewed `8edaea8142d9bb82141c0af0b8c75d37b977f1a3` checkout on logical CPU 2 with one numerical-library thread. Within each group, the three arms ran sequentially from the same saved planar incumbent with the same escape budget. Three repeats rotated the arm order. [Plan](plan.csv) · [Environment](environment.json) · [Run log](run.log)

## Final planar objectives and gains

Cells show the median final course objective and the median reduction from the shared incumbent across the three repeats. Lower objectives are better. [Raw trials](trials.csv)

| Instance | Escape window | Incumbent | Reviewed | Six unweighted | Three unweighted + three trust-weighted |
| --- | ---: | ---: | ---: | ---: | ---: |
| B_1 | 1.5 s | 3.7289330102e-06 | 3.6346501228e-06 (2.5284%) | 3.6353886808e-06 (2.5086%) | 3.6328929182e-06 (2.5755%) |
| B_1 | 10 s | 3.7289330102e-06 | 3.6622266174e-06 (1.7889%) | 3.6299753161e-06 (2.6538%) | 3.6415490413e-06 (2.3434%) |
| C_1 | 1.5 s | 1.2795672159e-05 | 1.2665816942e-05 (1.0148%) | 1.2690573613e-05 (0.8214%) | 1.2670704654e-05 (0.9766%) |
| C_1 | 10 s | 1.2795672159e-05 | 1.2626542102e-05 (1.3218%) | 1.2701443319e-05 (0.7364%) | 1.2731588840e-05 (0.5008%) |
| D_1 | 1.5 s | 4.3124506080e-05 | 4.2750583637e-05 (0.8671%) | 4.2824572207e-05 (0.6955%) | 4.2802824717e-05 (0.7459%) |
| D_1 | 10 s | 4.3124506080e-05 | 4.2728318710e-05 (0.9187%) | 4.2759599470e-05 (0.8462%) | 4.2787909110e-05 (0.7805%) |

The six-unweighted comparison with the reviewed arm measures both a broader unweighted pool and common-height ranking. The comparison between the two expanded arms holds the ranking rule and requested candidate count fixed. Both comparisons use equal escape time. Counts are wins / ties / losses for the first arm named, using the course's 0.01% tie tolerance. [Per-repeat comparisons](paired-results.csv)

| Escape window | Six unweighted vs reviewed | Mixed vs six unweighted | Mixed vs reviewed |
| --- | ---: | ---: | ---: |
| 1.5 s | 1 / 0 / 8 | 8 / 0 / 1 | 2 / 0 / 7 |
| 10 s | 3 / 0 / 6 | 0 / 0 / 9 | 3 / 0 / 6 |

On B_1 at 10 s, both expanded arms beat the reviewed policy in all three repeats. Six unweighted improved on reviewed lifting by a median **0.8806%**. The mixed arm selected a trust-weighted direction in all three repeats and started from a lower median lifted seed objective than six unweighted (`3.7275383600e-06` versus `3.7281421163e-06`). Six unweighted then finished with a lower planar objective in every repeat. On C_1 and D_1 at 10 s, the mixed arm chose unweighted seeds and the reviewed policy beat both expanded arms in all six groups. [Seed objectives](trials.csv) · [Paired gains](paired-results.csv)

At 1.5 s, the mixed arm's wins over six unweighted came from trials that used unweighted seeds. On B_1 and C_1 it used the reviewed backtracking fallback after the curvature cutoff. On D_1 both expanded arms ranked all six seeds and the mixed arm selected an unweighted seed in all three repeats. The reviewed arm still had the lowest final objective on every C_1 and D_1 short repeat. [Selection diagnostics](candidate-timings.csv)

## Selected directions and completed candidate counts

Counts are ranges over three repeats. A returned candidate has a Rayleigh quotient on the original Hessian. A verified candidate passes the original curvature check. A scored candidate has a completed objective evaluation at the shared seed height before the curvature cutoff. The reviewed arm verified all three requested modes in every trial and used its existing backtracking seed rule. [Per-arm counts](candidate-timings.csv)

| Instance | Escape window | Six returned / verified / scored | Mixed unweighted returned / verified | Mixed trust returned / verified | Mixed scored | Trust-weighted seeds selected |
| --- | ---: | --- | --- | --- | ---: | ---: |
| B_1 | 1.5 s | 6 / 5–6 / 0–6 | 3 / 3 | 0–3 / 0–1 | 0 | 0 / 3 |
| B_1 | 10 s | 6 / 6 / 6 | 3 / 3 | 3 / 3 | 6 | 3 / 3 |
| C_1 | 1.5 s | 6 / 6 / 6 | 3 / 3 | 3 / 2 | 0 | 0 / 3 |
| C_1 | 10 s | 6 / 6 / 6 | 3 / 3 | 3 / 3 | 6 | 0 / 3 |
| D_1 | 1.5 s | 6 / 6 / 6 | 3 / 3 | 3 / 3 | 6 | 0 / 3 |
| D_1 | 10 s | 6 / 6 / 6 | 3 / 3 | 3 / 3 | 6 | 0 / 3 |

Both expanded arms completed six shared-height scores in 12 of 18 groups, including all nine long groups and the three short D_1 groups. Those counts establish how many candidates reached the shared selector. The mixed arm incurred graph scoring and a separate eigensolve, and the ensuing 3D solves completed different numbers of evaluations. For example, on B_1 at 10 s the six-unweighted lifts took 4,425 evaluations per repeat, and the mixed lifts took 4,653–4,788. [Per-arm timings and evaluation counts](candidate-timings.csv)

## Curvature costs and deadline compliance

Curvature times are medians in milliseconds. They include Hessian assembly, eigensolves, and verification. The expanded-arm totals also include common-height seed scoring. Graph trust time is included in weighted analysis, which is included in the mixed curvature total. [Per-arm timings](candidate-timings.csv)

| Instance | Escape window | Reviewed curvature | Six unweighted curvature | Mixed curvature | Graph trust | Weighted analysis including graph trust |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B_1 | 1.5 s | 49.4 | 108.7 | 115.5 | 36.5 | 66.3 |
| B_1 | 10 s | 29.0 | 60.8 | 80.8 | 15.8 | 46.3 |
| C_1 | 1.5 s | 45.9 | 90.5 | 100.8 | 21.5 | 54.3 |
| C_1 | 10 s | 46.0 | 93.7 | 121.7 | 21.7 | 65.2 |
| D_1 | 1.5 s | 29.2 | 57.3 | 78.2 | 14.7 | 44.2 |
| D_1 | 10 s | 29.3 | 58.3 | 76.7 | 14.6 | 43.1 |

Measured curvature time exceeded the nominal 100 ms short cap in two six-unweighted and six mixed trials. The largest overrun was 17.5 ms. Each of those eight trials logged zero completed common-height scores and used unweighted backtracking. All 54 arms met their overall escape deadlines, with a minimum margin of **18.5 ms**. All three incumbents and all 54 returns had zero raw constraint violation, and rescoring reproduced every recorded course objective exactly. [Validation output](validation.txt) · [Raw stage reports](stages.jsonl) · [Saved returns](positions/)

## Reproduce

Run from a clean checkout of `8edaea8` with the pinned dependencies in `.venv`. The benchmark uses the bundled saved incumbents. The run used logical CPU 2, and `POLISH_CPU` selects the available core for a replay. [Reviewed benchmark protocol](../../../experiments/trust_guided_lifting/README.md)

```bash
source experiments/lbfgsb_polish/environment.sh
export POLISH_CPU=2
replay=results/trust-guided-lifting-replay
scratch=$(mktemp -d)
run_python -m experiments.trust_guided_lifting.benchmark plan \
  --only B_1 C_1 D_1 --run both --repeats 3 > "$scratch/plan.csv"
run_python -m experiments.trust_guided_lifting.benchmark timed "$replay" \
  --only B_1 C_1 D_1 --run both --repeats 3
cp -- "$scratch/plan.csv" "$replay/plan.csv"
```

From the checkout containing the archive, verify its checksums and regenerate the two analysis CSVs and validation output. [Analysis script](analyze.py)

```bash
source experiments/lbfgsb_polish/environment.sh
archive=docs/benchmarks/trust-guided-lifting-8edaea8
scratch=$(mktemp -d)
sha256sum --check "$archive/incumbent-SHA256SUMS"
(cd "$archive" && sha256sum --check SHA256SUMS)
run_python "$archive/analyze.py" "$archive" "$scratch/derived" > "$scratch/validation.txt"
cmp "$archive/paired-results.csv" "$scratch/derived/paired-results.csv"
cmp "$archive/candidate-timings.csv" "$scratch/derived/candidate-timings.csv"
cmp "$archive/validation.txt" "$scratch/validation.txt"
```
