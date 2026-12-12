# 07 Synthetic data

**Question.** Can we generate networks that look like the hidden test networks (up to 5,000 nodes, several holes, wrong distances) and come with true positions? The noise model is not given, so how much of it can we read off the public instances?

**Why it matters.** The public instances have no ground truth and only reach 2,500 nodes. Synthetic networks let the next milestones check runtime at 5,000 nodes (M1) and test our main conclusions against true positions (M2): MDS bending around holes, regional folds, detector accuracy, and lifting. **Rule:** solver decisions are still made on the public instances. Synthetic data is a guard and a source of position errors.

Branch `experiments/synthetic-data-check`, started from `feature/team-integration` at `5c7c86e`. Python 3.12.10, NumPy 2.5.5, SciPy 1.18.1, Windows 11, one machine.

Milestone M0 (the generator): parts `measurement_model.py`, `fingerprint.py`, `objective_level.py`, `generate.py`. Milestone M1 (runtime and scaling): parts `scaling.py`, `stages.py`, `slow_machine.py`, with the helpers `probe.py` and `suite.py` and the launcher `M1.cmd`. The generator itself is `experiments/pipelines/synthetic.py`, tested in `tests/test_synthetic.py`. Flow chart of every part: `results/validation/07-synthetic-data/figures/process.png` (made by `experiments/flowcharts.py`).

```sh
python -B experiments/validation/07-synthetic-data/run.py                    # all parts, about 5 minutes
python -B experiments/validation/07-synthetic-data/run.py --only generate    # one part
python -B experiments/validation/07-synthetic-data/run.py --plot-only        # redraw from results/validation/07-synthetic-data/tables/
python -B -m unittest tests.test_synthetic -v                     # generator tests, under a second
python -B -m experiments.pipelines.synthetic --family H --holes 3 --n 5000 --seed 0 --output results/H3.npz   # one instance
```

On Windows PowerShell, use `.\.venv\Scripts\python.exe` in place of `python`. `objective_level` runs the solver in-process. Run it with one numerical thread, as the grader does: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` (in PowerShell: `$env:OMP_NUM_THREADS=1; $env:OPENBLAS_NUM_THREADS=1`).

## The generator (`experiments/pipelines/synthetic.py`)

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

**Outputs** in `results/validation/07-synthetic-data/`:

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

**Process.** For each public instance, build twins with the same family, n and mean degree (`experiments.pipelines.synthetic.twin`), under 4 noise models × 2 seeds: correct-edge noise additive or multiplicative, and wrong distances uniform on [0, 2R] or, as a control, [0, R]. Compute truth-free statistics on each instance and each twin:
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

**Process.** The reviewed solver (`solvers/final/combined_solver.py`) at 5 s, in-process, one numerical thread, one run per instance. It runs on every public instance and on one twin per noise kind (seed 0, wrong distances uniform on [0, 2R]). Objectives are compared as objective / R_hat², because twins have a slightly different R. Also measured:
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

**Process.** `experiments.pipelines.synthetic.generate` with multiplicative noise and wrong distances uniform on [0, 2R], seeds 0, 1 and 2:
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

## M0 conclusion

1. **The public instances follow a simple, identifiable model:** a uniform disk graph in the region, wrong distances uniform on [0, 2R], δ = R / 16, and the regions above. The data alone shows every part of it except the kind of noise on correct distances.
2. **The noise kind is the one open choice.** Multiplicative 3% (1% on A) fits the solver-level fingerprint better and is the default. An M2 conclusion counts as reproduced only if it also holds with additive noise.
3. **Synthetic twins are as hard for the reviewed solver as the public instances**, to within 4% in normalized objective. That makes the suite a fair stand-in for runtime at 5,000 nodes (M1) and for position-error checks (M2).
4. **First M2 signal:** the solver beats the true positions on objective while placing 13-52% of nodes more than R from the truth. The objective cannot tell these layouts from the truth, so M2 should measure errors by region.

**Limits.** One machine, one solver run per instance in part 3, in-process timing. The hidden instances could use a different region (several holes) or noise, which only the handout describes. The generator does not check rigidity directly. It enforces minimum degree 3 and connectivity, like the public B-D instances.

**Next.** M1 runs the reviewed solver through the course runner on the suite at 5 s and 20 s, from a Windows Terminal launcher on a quiet machine. It measures deadline margin, stage times, memory and the 5 s → 20 s gap. The decision rule comes from experiment 06: if the gap stays under about 0.5% at 5,000 nodes, speed work stays shelved.

## M1: runtime and scaling

**Question.** Does the reviewed solver stay safe and effective on networks of up to 5,000 nodes? Do we need speed work (sparse-structure reuse, LU, JAX)?

**Decision rules, fixed before the runs.**
1. **Safety.** Every course-runner run must have status `ok` and return within 0.9 × budget. Any failure, or a return above 0.9 × budget, is a bug to fix before any speed work.
2. **Speed.** For each family, compare the median 5 s → 20 s gap at 5,000 nodes with the gap at public size (B-1500, C-2500, D-1500).
   - If the gap stays under about 0.5% at 5,000 nodes, speed work stays shelved, as concluded in experiment 06.
   - If it grows above 0.5% *and* the emulated 2× faster solver gains at least 0.5% there, speed work pays on large networks. The stage table then says which stage to speed up first: initialization, GNC, or lifting.
3. **Slower grader.** The loss of the emulated 2× slower machine at 5,000 nodes is reported as a risk, next to experiment 06's public-size figure (up to 1.9%).

**How to run.** All three parts depend on wall-clock deadlines. Close PyCharm, browsers and other programs, then run the launcher from Windows Terminal (about 55 minutes):

```bat
cd C:\Users\Lenovo\PycharmProjects\Convex-Optimization-Mid-Project-
experiments\validation\07-synthetic-data\M1.cmd
```

It regenerates the suite (same content hashes), then runs `scaling --fresh`, `stages` and `slow_machine` with one numerical thread, logging to `%TEMP%\exp07-m1.log`. One part alone: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/validation/07-synthetic-data/run.py --only scaling --instances C-5000` (name prefixes). `scaling` saves after every run and skips saved runs when restarted without `--fresh`.

### Scaling (`scaling.py`)

**Process.** The reviewed solver (`solvers/final/combined_solver.py`) through the course runner (fresh process, one CPU thread, exactly as graded). It runs on all 57 suite instances at 5 s and 20 s, one run each, with the budget order alternating by seed. Recorded per run: status, solver seconds, peak memory, objective, and position error against `x_true` (mirror-aware on B).

| File | Made by |
|---|---|
| `tables/scaling.csv` | one row per instance and budget |
| `tables/scaling-summary.csv`, `tables/scaling.md` | per configuration: statuses, slowest return as a share of the budget, peak memory, 5 s → 20 s gap (median and range over seeds), position errors |
| `figures/scaling.png` | gap, slowest return and memory against n, one line per family |

### Stages (`stages.py`)

**Process.** `probe.py` (the reviewed solver in a fresh process, one thread) on seed 0 of all 19 configurations at 5 s and 20 s. From the budget log it records when initialization, the squared warm-up, GNC and polishing ended, how many GNC rounds ran and whether GNC reached μ = 1, the lift status, and when the solver returned.

| File | Made by |
|---|---|
| `tables/stages.csv`, `tables/stages.md` | one row per configuration and budget |
| `figures/stages.png` | stage end times as bars, one per configuration |

### Slow machine (`slow_machine.py`)

**Process.** Experiment 06's emulation (`probe.py --factor N`): the reviewed 5 s recipe with its budget, lift escape and curvature cap all × N. It runs at N = 0.5 (a 2× slower machine), 1 and 2 (a 2× faster solver), in a fresh process with one thread. Configurations: every family at 5,000 nodes and B-1500, C-2500, D-1500 for comparison, 3 seeds each, with the factor order alternating by seed. Gain is the % lower objective than N = 1 on the same instance.

| File | Made by |
|---|---|
| `tables/slow-machine.csv` | one row per run |
| `tables/slow-machine-summary.csv`, `tables/slow-machine.md` | median and range of the gain at ×0.5 and ×2 per configuration; position errors |
| `figures/slow-machine.png` | gain against N, one line per configuration |

### Found while preparing M1

An in-process smoke test on seed 0, before the launcher run:
- **Squared loss at 5,000 nodes skips its start at 5 s.** `mds_start` estimates about 12 s for the dense n × n shortest paths and embedding on A-5000, so its deadline guard falls back to the random `x0`. The result is 230× the objective at the true positions (4.5e-6 against 1.9e-8). At 20 s the MDS start runs (3.8 s) and the solver comes within 1.6× of the truth objective. By the guard's own estimate (5e-7 n² s at mean degree 12, against the 4.25 s internal deadline), the cut-off at 5 s is about 2,900 nodes. The handout describes A as 64 nodes, so this is a risk only if a hidden squared-loss network is large. The fix would be landmark MDS on that route, as `hop_mds_start` already does.
- **Huber networks at 5,000 nodes finish every stage at 5 s.** C-5000 and H5-5000: initialization ends at 1.15-1.25 s, GNC reaches μ = 1, polishing ends at 2.74 s, the lift runs and improves, and the solver returns at 4.22-4.23 s.

### M1 result

Launcher run of 2026-12-05, 19:41-20:11, on a quiet machine; the log had no errors. Tables: `tables/scaling.md`, `tables/stages.md`, `tables/slow-machine.md`.

1. **Safety: passed.** All 114 course-runner runs returned `ok`. The slowest return was 0.85 × budget at both 5 s and 20 s, under the 0.9 limit. Peak memory was 315 MB (A-5000 at 20 s), and 149 MB or less on Huber networks.
2. **Speed: met only on B-5000, and only just. Speed work stays shelved.**
   - C-5000 (+0.10%), D-5000 (+0.13%) and every H configuration (0.00 to +0.28%) stay under 0.5%.
   - B-5000 has a gap of +0.57% and a ×2 gain of +0.65%, so it meets both thresholds. But it does so on 2 of 3 seeds only: seed 2 is worse at 20 s (−0.48%) and at ×2 (−0.59%). Position error does not improve (RMS 1.61 R at 5 s, 1.63 R at 20 s).
   - The extra time goes to polishing (ending at 2.7 s at 5 s and 12.1 s at 20 s), a stage the rule did not list. GNC reaches μ = 1 on every Huber run at both budgets.
   - We treat the B-5000 result as too weak and too inconsistent to act on.
3. **Slower grader.** A 2× slower machine loses 0.6 to 2.1% at 5,000 nodes (median per family; worst B-5000 −2.14%, C-5000 −1.72%). At public size the loss is about 0.1%. Experiment 06 measured up to 1.9% at public size.

**Also seen.**
- **A-5000 at 5 s fails, as predicted.** The squared-loss start is skipped, leaving 98% of nodes off by more than R and an objective 99.6% above the 20 s result. The handout's sizes are examples, not limits, but type A is called "small". A cheap safeguard is landmark MDS on the squared-loss route, as `hop_mds_start` already does.
- **Accuracy, not speed, is the open problem.** Many nodes are off by more than R at every size (B 42-52%, C 13-36%, D 30-56%), and 20 s does not change it. M2 asks why. These shares cannot be compared across sizes. R is set for a fixed mean degree in a fixed region, so it shrinks like 1/√n (about 1.8× smaller at 5,000 than at 1,500), and the network is more hops across. M2 compares each size with its own baseline instead (truth start and truth-local on the same instance).

## M2: accuracy against the true positions

**Question.** When the reviewed solver misplaces nodes on B, C and D, is the solver at fault (a better, correct layout exists and it misses it) or the data (the wrong layout fits the measurements better)? And what kind of error is it?

### Accuracy (`accuracy.py`)

**Process.** `start_probe.py` (fresh process, one thread, 5 s) on B-1500, B-5000, C-2500, C-5000, D-1500 and D-5000, 3 seeds each, in three variants of the reviewed solver (`solvers/final/combined_solver.py`). The start is swapped through the solver's `wrap_recipe` hook; no solver file changes.

| Variant | What runs |
|---|---|
| `reviewed` | the solver as graded |
| `truth_full` | the same recipe started from `x_true` + Gaussian noise of 0.1 R per coordinate |
| `truth_local` | only the final L-BFGS-B polish from `x_true`: the local minimum next to the truth |

- **Solver failure:** the reviewed objective is more than 0.5% above `truth_local`. This threshold was set after a smoke test on C-2500-s0 and D-1500-s0, before the full run.
- **Error classes:** each misplaced node of the reviewed solution (error > R) is classed by aligning its 2-hop neighborhood rigidly to the truth:
  - *shifted*: residual < 0.5 R with a rotation;
  - *flipped*: residual < 0.5 R only with a reflection;
  - *distorted*: no rigid fit.
- **Predictors:** Spearman correlation of the per-node error with hops to the nearest anchor, degree and the share of wrong edges.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/validation/07-synthetic-data/run.py --only accuracy   # about 6 minutes
python -B experiments/validation/07-synthetic-data/run.py --only accuracy --plot-only
```

| File | Made by |
|---|---|
| `tables/accuracy.csv` | one row per instance and variant: objective, objective at the truth, RMS error / R, share off by > R |
| `tables/accuracy-nodes.csv` | per reviewed solution: error classes, correlations, share off by > R per hop band |
| `tables/accuracy-summary.csv`, `tables/accuracy.md` | per configuration, medians over seeds |
| `figures/accuracy.png` | objective gap, error classes, share off; error maps of seed 0 at 5,000 nodes |

Returned positions are saved to `results/validation/07-synthetic-data/positions/` (gitignored, regenerated by the part).

### M2 result

Run of 2026-12-05 in PyCharm's terminal (not a quiet machine; 5 s results may shift by a few tenths of a percent).

1. **B and C: solver failures on all 12 instances.**
   - The reviewed objective is above the truth's local minimum: B by a median of +2.9% (range +1.1 to +6.4%), C by +0.8% (+0.7 to +2.8%).
   - Started near the truth, the same recipe keeps 4-8% of nodes off by more than R (against 19-51% from its own start) and ends 0.1-0.6% *below* `truth_local`.
   - Compared with the baseline at the same size, the 5,000-node networks are no worse on objective: B +2.92% at 1,500 nodes and +2.88% at 5,000, C +0.86% at 2,500 and +0.79% at 5,000. Nodes off by more than R, reviewed against truth start: B 0.50 vs 0.05 at 1,500 and 0.51 vs 0.04 at 5,000, so no change with size. C 0.19 vs 0.08 at 2,500 and 0.37 vs 0.04 at 5,000, so C's positions are worse at 5,000 even though its objective gap is not.
   - So on the synthetic networks the start is what fails on B and C, and a better start could lower the objective by about 1-3%. That is more than any speed-up measured in experiment 06 or M1.
   - This sets targets, not solver changes. The noise type of the public instances is not identifiable (M0), so the result must first hold under the additive noise model too. Any change must then win on the public instances through the course runner.
2. **D: a data failure.**
   - The reviewed objective is 1.0-1.3% *below* the truth's local minimum.
   - Started near the truth, the recipe still drifts to layouts with 24-51% of nodes off by more than R, and lower objectives.
   - With 40% wrong distances, wrong layouts fit the data better than the truth. No method that minimizes the objective will be more accurate on D, and for the grade D is fine.
3. **Kind of error.**
   - Most misplaced nodes are *distorted* (B and C 52-69%) or *shifted* (20-46%). Folds detected locally are few (2-13%).
   - At 5,000 nodes the shifted share grows (B 20 → 46%, C 25 → 39%, D 43 → 69%): large patches are right locally but misplaced as a whole. This is a change in the kind of error, not in how much error there is. R is smaller at 5,000 nodes, so the two sizes do not use the same threshold.
   - On B-5000-s0 the misplaced nodes cover the strip's lower half, below the anchors' line, along its whole length: one side of the strip is folded across the anchor line.
4. **Local predictors are weak.**
   - Error grows with hops to the nearest anchor on C and D (Spearman +0.10 to +0.47) but not on B (−0.23 to +0.12).
   - It falls with degree (−0.04 to −0.34) and does not depend on the node's share of wrong edges (about 0).
   - Failure here is global (a bad start), not local.

**Caveats.** `truth_local` itself leaves 1-16% of D's nodes off by more than R (0-1% on B and C), so part of D's error is the noise floor. The synthetic measurement model was fitted to the public instances (M0), but it is a model.

### Noise-model check

**Process.** The same accuracy part on twins of the same 18 instances with additive noise (`--noise additive`). With the same seed, the geometry, the edges and the set of wrong distances are identical; only the noise scale changes. Twins and positions are written to `instances-additive/` and `positions-additive/` (gitignored). Tables: `tables/accuracy-additive*.csv`, `tables/accuracy-additive.md`; figure `figures/accuracy-additive.png`.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/validation/07-synthetic-data/run.py --only accuracy --noise additive   # about 6 minutes
```

**Result (2026-12-05, PyCharm's terminal).** Every verdict holds; only the sizes shift a little.

| config | reviewed above truth-local, multiplicative | additive |
|---|---:|---:|
| B-1500 | +2.92% | +2.49% |
| B-5000 | +2.88% | +3.00% |
| C-2500 | +0.86% | +1.08% (one seed only +0.14%) |
| C-5000 | +0.79% | +1.21% |
| D-1500 | −0.99% | −0.87% |
| D-5000 | −1.29% | −1.21% |

**Targets for the next experiments (synthetic, both noise models):** shrink the B gap (about 2.5-3%) and the C gap (about 1%) to the truth's local minimum, without worsening D or A. Whether an idea is adopted is decided on the public instances through the course runner, not here.
