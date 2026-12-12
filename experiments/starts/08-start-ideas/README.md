# 08 Start ideas

**Question.** Experiment 07 (M2) found that on synthetic B and C networks the reviewed solver ends above the local minimum next to the true positions. The gap is about 2.5-3% on B and about 1% on C, under both noise models, and the same recipe started near the truth closes it. D is a data failure: wrong layouts fit better than the truth. Can a different start close the B and C gaps?

**Ground rules.**
- Synthetic networks set targets and screen ideas. They do not decide: the noise type of the public instances is not identifiable (07, M0).
- An idea is adopted only if it beats the reviewed solver (`solvers/final/combined_solver.py`, GNC + lifting) on the public instances through the course runner, in a later milestone.
- Only the start changes. Warm-up, GNC, polish and lifting stay the reviewed solver's, swapped in through its `wrap_recipe` hook. No solver file changes.

Papers behind the ideas, in `papers/`:
- Shang & Ruml 2004, *Improved MDS-based localization* (MDS-MAP(P): local maps, merged).
- Cucuringu, Lipman & Singer 2012, *Sensor network localization by eigenvector synchronization over the Euclidean group* (ASAP: patches placed by synchronization).
- Cucuringu, Singer & Cowburn 2012, *Eigenvector synchronization, graph rigidity and the molecule problem* (rigid patches).
- Moore et al. 2004, *Robust distributed network localization with noisy range measurements* (flip ambiguity).

## What goes wrong on B (diagnosis before the scan)

On the M2 positions of experiment 07 (B-1500 and B-5000, seeds 0-2), with the true positions:
- **Not a fold across the anchor line.** Mirroring across that line fixes only 4-13% of the misplaced nodes.
- **One side of the strip is crushed onto the anchor line.** On B-5000-s0, nodes truly 0.045 below the midline end 0.009 below it, while the upper side is right. On seed 1 it is the upper side. The solver's strip is about half as wide as the true one (median distance from the midline 0.012-0.019 against 0.025).
- **The start causes it.** Following B-5000-s0 and B-1500-s0 stage by stage, the hop-count MDS start already puts the anchor line off-center. One side is crushed (−0.011 and −0.007 against about −0.04 true) and the other side sticks out past the strip edge (+0.052 and +0.059). Warm-up, GNC, polish and lifting lower the objective but never undo it.
- **A 2-D affine correction of the start does not help** (prototype, 3 instances). It lowers the start's objective by 20-30%, but after the full recipe the objective is 0.1-0.7% higher than with the reviewed start. The start's error is not a shift or a stretch. Kept as the `affine` start in the scan, to measure this on all instances.

## Start scan (`start_scan.py`)

**Process.** `probe.py` (fresh process, one thread, 5 s) runs the reviewed solver with each start below. It covers the 18 accuracy instances of experiment 07 (B-1500, B-5000, C-2500, C-5000, D-1500, D-5000, seeds 0-2) under both noise models: 216 runs, with the start order rotating by instance. Score: the gap, the % by which the objective is above experiment 07's `truth_local` on the same instance.

| Start | What it is |
|---|---|
| `reviewed` | the solver's own: hop-count MDS on collinear anchors (B), else rubber band + spread |
| `hop_mds` | hop-count MDS on every instance |
| `rubber_band` | rubber band + spread on every instance |
| `trust_aware` | the reviewed choice on the edges the graph detectors trust (`gnc_v5_lbfgsb_trust_initializer.py`) |
| `trusted_mds` | MDS-MAP with shortest paths over d / trust |
| `affine` | the reviewed start, then the 2-D affine map of the free nodes that minimizes the graded objective |

**Decision rules, fixed before the run.** A start becomes a candidate for the public-instance check if, for B or for C:
1. its median paired change against `reviewed` is at most −0.3 gap points at *both* sizes;
2. it is better (by more than 0.1 points) on at least 4 of the 6 runs (3 seeds × 2 noise models) at both sizes;
3. it is not worse on D by more than 0.3 points (median), unless it would be used on B or C only, chosen from data the solver can see (for example collinear anchors for B).

If no start qualifies, the next part builds patch starts (MDS-MAP(P), then ASAP).

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/starts/08-start-ideas/run.py --only start_scan   # about 25 minutes
python -B experiments/starts/08-start-ideas/run.py --only start_scan --plot-only
```

| File | Made by |
|---|---|
| `tables/start-scan.csv` | one row per run: start time and objective, final objective, gap, position errors |
| `tables/start-scan-summary.csv`, `tables/start-scan.md` | per configuration and start: median gap and range, paired change against `reviewed`, better / worse counts |
| `figures/start-scan.png` | median gap per configuration and start |

### Result

Run of 2026-12-06 in PyCharm's terminal, 216 runs with no errors. Table: `tables/start-scan.md`.

**No start meets the rules, so the next part builds patch starts.**

| | B-1500 | B-5000 | C-2500 | C-5000 | D-1500 | D-5000 |
|---|---:|---:|---:|---:|---:|---:|
| reviewed: gap to truth-local (median) | +2.57% | +2.93% | +0.96% | +0.70% | −0.93% | −1.27% |
| best change vs reviewed, at this size | trusted_mds −0.52 (5/1) | none better | trust_aware −0.37 (4/1) | rubber_band −0.08 (3/0) | — | — |

- **Run noise is about ±0.1 points.** On C and D the reviewed start *is* rubber band + spread, so `rubber_band` reruns the same start: its paired change is −0.08 to +0.01. Changes smaller than that are noise.
- **`trusted_mds` is the best start on B-1500** (−0.52 points, better on 5 of 6 runs). But it fails above about 2,000 nodes: on B-5000, C-2500, C-5000 and D-5000 its time guard for the dense n × n shortest paths gives up in 0.02-0.05 s, and it returns the random x0 (gap +4 to +13%). This is the same guard as A-5000's squared-loss route in experiment 07. The method itself is not tested above that size.
- **`trust_aware` helps C-2500** (−0.37, 4 of 6) but not C-5000 (+0.25), and on B it is mixed at 1,500 nodes and worse at 5,000 (+1.57).
- **`hop_mds` on C** is much worse (+1.5 to +4.8 points): hop counts lose the U's shape. On B it is the reviewed start (same result).
- **`affine` confirms the prototype:** no help anywhere (−0.01 to +0.68 points). The B start's error is not a shift or a stretch.
- **D:** every start that runs at D's size ends within ±0.1 points of reviewed. D stays a data failure, whatever the start.

**Leads for the next parts.**
1. **A landmark version of `trusted_mds`.** It would compute shortest paths over d / trust from a few hundred landmarks only, as `hop_mds` already does. That would test whether the B-1500 gain carries to 5,000 nodes, and it is small, built from existing pieces.
2. **Patch starts** (MDS-MAP(P), then ASAP). They target what M2 measured: locally right, globally misplaced pieces, and B's crushed side.

## Landmark scan (`landmark_scan.py`)

**Question.** Does `trusted_mds`'s gain on B-1500 carry to 5,000 nodes, once its time guard no longer skips it?

**Start.** `trusted_lmds` (`landmark_trusted_mds.py`) is `trusted_mds` with shortest paths from 400 landmarks only (all anchors plus random sensors), each node placed by landmark MDS. It is the same scheme as `hop_mds`, but with edge lengths d / trust instead of hop counts. It is built from existing pieces (`core/trust.edge_trust`, `hop_mds.landmark_mds`, `mds.align_to_anchors`), with no solver file changes. It takes about 0.5 s at 5,000 nodes: 0.05 s trust, 0.4-0.5 s paths, 0.03 s embedding. With 1,000 or 1,500 landmarks the start's objective is within 0.5%, so 400 is enough.

**Process.** The same 18 instances × 2 noise models and the same probe (fresh process, one thread, 5 s) as the start scan. `reviewed` and `trusted_lmds` run everywhere. The full `trusted_mds` also runs where it fits (n ≤ 2,000), to check that landmarks lose nothing. Everything runs fresh in rotating order (84 runs), so each change is paired under the same machine load. The decision rules are the start scan's.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/starts/08-start-ideas/run.py --only landmark_scan   # about 9 minutes
python -B experiments/starts/08-start-ideas/run.py --only landmark_scan --plot-only
```

| File | Made by |
|---|---|
| `tables/landmark-scan.csv` | one row per run, same columns as `start-scan.csv` |
| `tables/landmark-scan-summary.csv`, `tables/landmark-scan.md` | per configuration and start: median gap, paired change against `reviewed`, better / worse counts |
| `figures/landmark-scan.png` | median gap per configuration and start |
| `figures/process.png` | process flowchart of both parts (`experiments/flowcharts.py`) |

### Result

Run of 2026-12-06 in PyCharm's terminal, 84 runs, no errors, longest 4.23 s. Table: `tables/landmark-scan.md`.

**`trusted_lmds` does not qualify. The B-1500 gain is real, but it does not carry to 5,000 nodes.**

| change vs reviewed (median gap points; better / worse of 6) | B-1500 | B-5000 | C-2500 | C-5000 | D-1500 | D-5000 |
|---|---:|---:|---:|---:|---:|---:|
| `trusted_lmds` | −0.80 (5/1) | +0.28 (2/3) | +1.63 (0/6) | +5.00 (0/6) | −0.17 (4/1) | −0.00 (2/2) |
| `trusted_mds` (full paths) | −0.79 (5/1) | skipped | skipped | skipped | −0.23 (4/2) | skipped |

- **Landmarks lose nothing.** At 1,500 nodes `trusted_lmds` and the full `trusted_mds` give the same change (−0.80 and −0.79). The B-1500 gain also repeats: −0.52 in the start scan, −0.80 here.
- **B-5000 depends on the seed.** The change is −1.4 on seed 0, about 0 on seed 1, and +2.6 / +3.0 on seed 2 (both noise models agree). So the start is not the only problem at that size, and a trusted global MDS of a long thin strip can still go wrong.
- **C is much worse** (+1.6 at 2,500, +5.0 at 5,000, worse on every run). Global MDS of shortest paths flattens the U, as `hop_mds` did in the start scan. Trust weights do not fix that.
- **D is unchanged** (within run noise at 5,000; −0.2 at 1,500, below the 0.3 rule).

**What this tells the next part.** A single global MDS, with or without trust, is fine on small B but not on long or bent shapes. Patch starts (MDS-MAP(P), then ASAP) build the layout from small local maps that are right on their own, which is the missing piece on B-5000 and C. A B-only use of trusted MDS would still be a data-visible choice (collinear anchors), but it fails rule 1 at B-5000.

## Conclusion

1. **No start qualifies, so the reviewed solver stays as it is.** Six starts in the start scan and the landmark `trusted_mds` were each checked against the pre-registered rules on the 18 instances under both noise models. None passed. Nothing goes to the public-instance check.
2. **B's gap comes from the start, but not from a simple error in it.** The hop-count MDS start puts the anchor line off-center, crushes one side of the strip and stretches the other, and no later stage undoes it. It is not a fold (mirroring fixes 4-13% of misplaced nodes) and not a shift or stretch (the `affine` start does not help).
3. **A single global MDS works only on small, convex-ish shapes.** Trusted MDS lowers B-1500's gap by 0.5-0.8 points, with or without landmarks. At 5,000 nodes on B the result depends on the seed (−1.4 to +3.0). On C's U shape global MDS is clearly worse (+1.6 to +5.0), with or without trust weights, because shortest paths flatten the U.
4. **D is unchanged by any start.** Every start that runs ends within run noise or under the 0.3-point rule. D remains a data failure (experiment 07).
5. **All comparisons here are against the reviewed solver on the same instance.** Gaps are % above the same instance's `truth_local`, and changes are paired. None of them compares sizes with each other. Run noise is about ±0.1 points.

**Untested lead.** Patch starts (MDS-MAP(P), then ASAP) build the layout from small local maps that are each right on their own. That is what B-5000 and C appear to need. They are a larger piece of work with an upper bound of about 3% on B and 1% on C, and only on synthetic data. We stop here and do not build them in this experiment.

**Limits.** Synthetic networks only, one machine, PyCharm's terminal (not a quiet machine), 5 s budget, 3 seeds per configuration. Per the ground rules, none of this changes the solver without a win on the public instances.
