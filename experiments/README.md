
# Experiments

The team research index covers work since the team merge, with tagged reports, saved results, and separate branches for new experiments. [Team integration research](../docs/research/team-integration.md)

The numbered graph and trust experiments keep code and write-ups here and outputs in
`results/` under the same folder name:

```
experiments/NN-name/
    README.md      question; per part: process, outputs (which process made each file), result;
                   then the conclusion
    run.py         runs every part (--only PART for one, --plot-only to redraw)
    <part>.py      one part: measures, writes tables, draws figures
results/NN-name/
    tables/        numbers: CSV and Markdown (plus saved positions .npy/.npz for redrawing)
    figures/       PNG; each title names the experiment, and its subtitle names the process and budget
```

`experiments/common.py` holds what the scripts share: solver names and colors (a solver keeps its
color in every figure), the course-runner call, the comparison with the best baseline, and the
plot helpers. `results/NN-name/` folders are tracked by Git; loose files in `results/` are not.
Older loose outputs were moved to `results/archive/` (not tracked).

## How to read the results

- **There is no ground truth.** The public instances do not include true positions. The only
  score is the official objective, compared with the two course baselines (`mds_pgd.py`,
  `levenberg_marquardt.py`) on the same instance and budget. "Ratio" means objective divided by
  the lower of the two baseline objectives, so below 1 beats both baselines.
- **Layout figures check shape, not score.** B should look like a straight strip about 0.1 wide,
  C like a U around a hole, D like a filled square.
- **Two ways a solver is run.** *Course runner*: a separate process with one CPU thread, exactly
  as graded (`experiments.pipelines.benchmark`, `run_in_course_runner`). *In-process*: called directly from
  the script, which is faster for sweeps. Run in-process scripts with
  `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` to match the grader. Repeated runs differ slightly,
  because LM completes a different number of iterations in the time.

## Run

These commands apply to the numbered experiments. Reproduce the lifting and performance studies using the commands in their individual write-ups.

```sh
python -B experiments/NN-name/run.py                   # recompute and redraw every part
python -B experiments/NN-name/run.py --only PART       # one part
python -B experiments/NN-name/run.py --plot-only       # redraw from results/NN-name/tables/
python -B experiments/flowcharts.py                # redraw every process flow chart
```

Every experiment has `results/NN-name/figures/process.png`, a flow chart of its process with one
section per part (in the
spirit of AlphaFold's architecture figure): box color is the step type, a dashed frame with a
return arrow is a repeated block, and each branch ends in the files it writes.

## Index

| Experiment | Parts | Question | Answer |
|---|---|---|---|
| [01-graph-and-outliers](01-graph-and-outliers/README.md) | graph_structure, outlier_ensemble | What do the distances say about wrong edges, and can detectors find them? | Triangle flags track the wrong-distance rate; the ensemble beats any single detector |
| [02-refinement-ablations](02-refinement-ablations/README.md) | weight_sweep, recycling, edge_pruning | Do weights, recycling, or pruning during the optimization help? | Only a few percent; the trusted start is the gain |
| [03-benchmark-and-layouts](03-benchmark-and-layouts/README.md) | benchmark, fold_strain | As graded, do we beat both baselines, and where are the errors? | trusted_mds_lm never loses at 20 s; errors are regional on B and C |
| [04-a-optimality](04-a-optimality/README.md) | (one) | Can type A still improve? | No: we already reach the best of 300 restarts |
| [05-headroom](05-headroom/README.md) | breadth, depth | With unlimited time, how much lower can B, C and D go, and from depth or breadth? | Little: 1.3–1.7% on B (from the start; trusted warm-up wins on all 3), ≤0.4% on C and D |
| [06-speed-at-5s](06-speed-at-5s/README.md) | speedup, speedup20, course | Would an N× faster 5 s solver (sparse reuse, LU, JAX) score better? | No: 5 s already matches 20 s, and even ×4 gains nothing beyond noise |
| [07-synthetic-data](07-synthetic-data/README.md) | measurement_model, fingerprint, objective_level, generate, scaling, stages, slow_machine, accuracy | Can we generate networks like the hidden ones, with true positions, and how does the solver do on them? | Yes: disk graph, wrong distances uniform on [0, 2R], delta = R/16; twins are as hard as the public instances (within 4%). Safe up to 5,000 nodes; B and C end 1–3% above the truth's local minimum because of the start; D is a data failure |
| [08-start-ideas](08-start-ideas/README.md) | start_scan, landmark_scan | Can a different start close the B and C gaps found in 07? | No: no start passes the decision rules fixed before the run; the reviewed solver stays. Patch starts (MDS-MAP(P), ASAP) are the untested lead |
| [09-best-of-starts](09-best-of-starts/README.md) | choice, course | Does keeping the better of the reviewed start and trusted MDS (after warm-up) beat the reviewed solver as graded? | No: fails the decision rules on B, C and D (pooled −0.07% / +0.02% / −0.02% at 20 s); the lower warmed objective does not predict the final result, and at 5 s the second start never fits |
| [11-harmonic-weight-ensemble](11-harmonic-weight-ensemble/README.md) | sweep, lifting, analysis | Does an ensemble of rubber-band starts with random spring weights help on C and D? | No: the best of 4 starts gains ~0.13% before lifting and the gain does not survive lifting; equal weights are a strong default |

## Localization solver experiments

- [L-BFGS-B polishing](lbfgsb_polish/README.md), [optimization profiling](optimization_performance/README.md), and [fused edge evaluation](fused_edge_evaluation/README.md)
- [Dimension lifting](dimension_lifting/README.md), [height continuation](lifting_continuation/README.md), and [lifting integration](lifting_integration/README.md)
- [Short lifting](short_lifting/README.md), [repeated lifting](repeated_lifting/README.md), and [combined lifting and trajectory viewers](combined_lifting/README.md)
- [Archived course benchmark](../docs/benchmarks/final-4944b15/REPORT.md)
