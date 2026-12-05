# 07 Synthetic data

**Question.** Can we generate networks that look like the hidden test networks (up to 5,000 nodes, several holes, wrong distances) and come with true positions? The noise model is not given, so how much of it can we read off the public instances?

**Why it matters.** The public instances have no ground truth and only reach 2,500 nodes. Synthetic networks let the next milestones check runtime at 5,000 nodes (M1) and test our main conclusions against true positions (M2): MDS bending around holes, regional folds, detector accuracy, and lifting. **Rule:** solver decisions are still made on the public instances. Synthetic data is a guard and a source of position errors.

Branch `experiments/synthetic-data-check`, started from `feature/team-integration` at `5c7c86e`. Python 3.12.10, NumPy 2.5.5, SciPy 1.18.1, Windows 11, one machine.

Parts: `measurement_model.py`, `fingerprint.py`, `objective_level.py`, `generate.py`. The generator itself is `pipelines/synthetic.py`, tested in `tests/test_synthetic.py`. Flow chart of every part: `results/07-synthetic-data/figures/process.png` (made by `experiments/flowcharts.py`).

```sh
python -B experiments/07-synthetic-data/run.py                    # all parts, about 5 minutes
python -B experiments/07-synthetic-data/run.py --only generate    # one part
python -B experiments/07-synthetic-data/run.py --plot-only        # redraw from results/07-synthetic-data/tables/
python -B -m unittest tests.test_synthetic -v                     # generator tests, under a second
python -B -m pipelines.synthetic --family H --holes 3 --n 5000 --seed 0 --output results/H3.npz   # one instance
```

On Windows PowerShell, use `.\.venv\Scripts\python.exe` in place of `python`. `objective_level` runs the solver in-process. Run it with one numerical thread, as the grader does: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` (in PowerShell: `$env:OMP_NUM_THREADS=1; $env:OPENBLAS_NUM_THREADS=1`).

## The generator (`pipelines/synthetic.py`)

| Step | What it does | Where the choice comes from |
|---|---|---|
| Region | Square; strip 0.1 wide along y = 0.5; U (square minus [0.25, 0.75] x [0.3, 1]); square with k round holes (total hole area 0.2, holes and border 0.05 apart) | Part 1, step 2 (A, B, C, D); holes: the handout's "several holes" |
| Sensors | Uniform in the region | Part 1: the degree-range relation matches a uniform disk graph |
| Edges | Every pair closer than R (disk graph); R set by bisection to a target mean degree, drawn from the handout's range | Part 1, step 1 |
| Repair | Free nodes with fewer than 3 neighbors, or outside the largest component, move to new random spots until none is left | Public B-D: minimum degree 3, connected |
| Anchors | Nearest nodes to the corners inset by 0.05 (A, C, D, H) or to evenly spaced points on the middle line (B), plus random nodes | Public anchor positions |
| Correct distance | d = \|l (1 + 0.03 e)\|, e standard normal (A: 0.01). Additive noise, d = \|l + 0.03 R e\|, is an option | Parts 2 and 3 |
| Wrong distance | With probability 0.3 (B, C, H) or 0.4 (D), d is uniform on [0, 2R], independent of l | Part 1, step 1 |
| Delta | R / 16 (Huber) | Part 1, step 1 |
| x0 | Uniform in the box, anchors in place | Course instances |

Each `.npz` loads with `problem.load` and has two extra keys: `x_true` (true positions) and `wrong` (a boolean mask of wrong edges). Its meta also has a `synthetic` entry with every setting. A 5,000-node instance takes 0.25 s to generate.

## Part 1: measurement model (`measurement_model.py`)

**Question.** How were the public instances made? The data alone is the only source.

**Process.** No solver and no positions.
1. Histogram of all measured distances per instance, with R_hat = max(d) / 2, or max(d) on A, which has no wrong distances. From it: δ / R_hat, the share of distances beyond 1.1 R_hat (only wrong distances can be there), the wrong rate that share implies if wrong distances are uniform on [0, 2R], and how flat that tail is (coefficient of variation over 9 bins).
2. Region calibration. Sample n uniform points in candidate regions and compute the mean degree of the disk graph with radius R_hat, averaged over 3 seeds. Compare with the public mean degree. A region with the wrong area or boundary misses it.

**Outputs** in `results/07-synthetic-data/`:

| File | Made by |
|---|---|
| `tables/distances.csv` | step 1: R_hat, δ / R_hat, tail share, implied wrong rate, tail flatness per instance |
| `tables/regions.csv` | step 2: simulated against public mean degree per candidate region |
| `figures/distance-histograms.png` | step 1: d / R_hat on A_1-D_1 |

**Result.**
- **Correct edges form a disk graph.** The histogram rises roughly linearly up to R_hat, as lengths in a disk graph do, and drops sharply there.
- **Wrong distances are uniform on [0, 2R].** Beyond R_hat the histogram is flat out to 2R_hat. The tail's coefficient of variation is 0.03-0.09, which is Poisson noise at these counts. The wrong rate implied by the tail is 0.295-0.304 on B and C (stated 0.3) and 0.398-0.411 on D (stated 0.4).
- **δ = R / 16.** δ / R_hat is 0.0624-0.0631 on all nine Huber instances.
- **Regions.** D's unit square is off by -1.2% to +0.1%. B's strip of width 0.10 is off by -3.4% to -0.7%, against +8% to +22% for widths 0.08 and 0.09. C is a U with the hole at [0.25, 0.75] x [0.3, 1]: +0.3% to +3.1%, while narrower holes give -7% to -17%. A is off by -12% to 0%, but with only 64 nodes per instance its degree is noisy.

## Part 2: fingerprint (`fingerprint.py`)

**Question.** Which noise model gives twins that look like the public instances in statistics a solver can see?

**Process.** For each public instance, build twins with the same family, n and mean degree (`pipelines.synthetic.twin`), under 4 noise models × 2 seeds: correct-edge noise additive or multiplicative, and wrong distances uniform on [0, 2R] or, as a control, [0, R]. Compute truth-free statistics on each instance and each twin:
- mean, minimum and maximum degree
- quantiles of d / max(d)
- share of distances beyond 0.55 max(d)
- violated-triangle and flagged-edge shares
- most hops to an anchor, and anchor detour
- the Kolmogorov-Smirnov distance between the twin's d / max(d) and the public one

**Outputs:**

| File | Made by |
|---|---|
| `tables/fingerprint.csv` | one row per instance, source (public or noise model) and seed |
| `tables/fingerprint-summary.md` | means per family and source |
| `figures/fingerprint.png` | violated triangles, tail share, KS distance per family and source |

**Result.**
- **[0, 2R] wrong distances match, and the [0, R] control does not.** KS distance to public is 0.010-0.014 with [0, 2R] and 0.40-0.47 with [0, R]. The control also gives 27-32% violated triangles where the public instances have 38-45%.
- **The noise kind cannot be read from these statistics.** Violated triangles: B public 0.384, additive 0.393, multiplicative 0.382. C: 0.388, 0.389, 0.379. D: 0.447, 0.443, 0.437. A: 0.051, 0.061, 0.046. Each model is closer on some families.
- Graph shape matches. Degrees, distance quantiles and the most hops to an anchor (B 10-11, C 14-16, D 11) agree. Anchor detour is 2.2 on C twins against 2.5 on public C, because the random extra anchors differ.

## Part 3: objective level (`objective_level.py`)

**Question.** Does the reviewed solver find the twins as hard as the public instances? Which noise kind matches better? How far is its solution from the true positions?

**Process.** The reviewed solver (`solvers/gnc_v5_lbfgsb_combined_lifting.py`) at 5 s, in-process, one numerical thread, one run per instance. It runs on every public instance and on one twin per noise kind (seed 0, wrong distances uniform on [0, 2R]). Objectives are compared as objective / R_hat², because twins have a slightly different R. Also measured:
- share of edges with |r| > δ
- on twins only: objective at x_true, RMS position error in units of R, and the share of nodes off by more than R

B has collinear anchors, so the mirror image across the anchor line fits every distance equally well. The error there is also computed for the mirrored solution, and the smaller one counts.

**Outputs:**

| File | Made by |
|---|---|
| `tables/objective-level.csv`, `tables/objective-level.md` | one row per instance and source |
| `figures/objective-level.png` | objective / R_hat² and share \|r\| > δ per instance |

**Result.**

| Family | Public objective / R² | Multiplicative twin | Additive twin | Share \|r\| > δ: public / mult. / add. |
|---|---|---|---|---|
| A | 1.30-1.66e-5 | 1.33-1.35e-5 | 2.92-2.97e-5 | (squared loss) |
| B | 0.0098-0.0103 | 0.0100-0.0102 | 0.0100-0.0104 | 0.378-0.396 / 0.383-0.389 / 0.395-0.417 |
| C | 0.0100-0.0102 | 0.0099-0.0100 | 0.0100-0.0101 | 0.362-0.386 / 0.365-0.387 / 0.382-0.412 |
| D | 0.0119-0.0130 | 0.0119-0.0125 | 0.0119-0.0126 | 0.494-0.506 / 0.494-0.508 / 0.503-0.512 |

- **The twins are as hard as the public instances.** On B-D, the normalized objective of twins is within 4% of the public one on every instance, under both noise kinds.
- **Multiplicative noise fits better.** On A, where noise is all the objective measures, additive twins score twice the public value and multiplicative twins match it. On B-D, the share of edges with |r| > δ is closer with multiplicative noise on 7 of 9 instances. So it is the default. Additive stays an option for sensitivity checks.
- **A first look at M2.** On B-D twins the solver's objective is 3-17% *below* the objective at the true positions. Yet the RMS position error is 0.7-2.9 R, and 13-52% of nodes (multiplicative twins) are off by more than R. One B_3 twin came back as the mirror image of the strip; counted as mirrored, its error drops from 3.0 R to 1.1 R. With 30-40% wrong distances, a lower objective does not mean truer positions. A is solved exactly (error ≤ 0.009 R).

## Part 4: generate (`generate.py`)

**Process.** `pipelines.synthetic.generate` with multiplicative noise and wrong distances uniform on [0, 2R], seeds 0, 1 and 2:
- A at n = 64 and 5,000 (squared loss; 5,000 exercises the dense MDS route)
- B, C and D at n = 1,500, 2,500 and 5,000
- H0, H1, H3 and H5 (0, 1, 3 or 5 holes) at n = 2,500 and 5,000

57 instances in total.

**Outputs:**

| File | Made by |
|---|---|
| `instances/<family>-<n>-s<seed>.npz` | the instances. Not tracked by Git; this part regenerates them exactly |
| `tables/manifest.csv` | settings, R, δ, edges, degrees, wrong share, objective at x_true, generation time, SHA-256 of the arrays and meta |
| `figures/suite-layouts.png` | true positions of one instance per family |

**Result.** All 57 are connected with minimum free degree 3. Mean degree is 12.0-17.0 and the wrong share is within 0.005 of the target. The largest has 42,383 edges, against 19,830 on C_3. Generating one takes at most 0.25 s. The manifest's `content_sha256` identifies each instance. Regenerating gives the same hashes on the same NumPy version.

## Conclusion

1. **The public instances follow a simple, identifiable model:** a uniform disk graph in the region, wrong distances uniform on [0, 2R], δ = R / 16, and the regions above. The data alone shows every part of it except the kind of noise on correct distances.
2. **The noise kind is the one open choice.** Multiplicative 3% (1% on A) fits the solver-level fingerprint better and is the default. An M2 conclusion counts as reproduced only if it also holds with additive noise.
3. **Synthetic twins are as hard for the reviewed solver as the public instances**, to within 4% in normalized objective. That makes the suite a fair stand-in for runtime at 5,000 nodes (M1) and for position-error checks (M2).
4. **First M2 signal:** the solver beats the true positions on objective while placing 13-52% of nodes more than R from the truth. The objective cannot tell these layouts from the truth, so M2 should measure errors by region.

**Limits.** One machine, one solver run per instance in part 3, in-process timing. The hidden instances could use a different region (several holes) or noise, which only the handout describes. The generator does not check rigidity directly. It enforces minimum degree 3 and connectivity, like the public B-D instances.

**Next.** M1 runs the reviewed solver through the course runner on the suite at 5 s and 20 s, from a Windows Terminal launcher on a quiet machine. It measures deadline margin, stage times, memory and the 5 s → 20 s gap. The decision rule comes from experiment 06: if the gap stays under about 0.5% at 5,000 nodes, speed work stays shelved.
