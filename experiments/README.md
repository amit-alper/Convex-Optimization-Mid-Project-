# Experiments

Each experiment answers one question. Its code and write-up live here; its outputs live in
`results/` under the same folder name:

```
experiments/NN-name/
    README.md      question, process, result, conclusion, and which process made each output file
    run.py         reproduces every output (run from the repository root)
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
  as graded (`pipelines.benchmark`, `run_in_course_runner`). *In-process*: called directly from
  the script, which is faster for sweeps. Run in-process scripts with
  `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` to match the grader. Repeated runs differ slightly,
  because LM completes a different number of iterations in the time.

## Run

```sh
python -B experiments/NN-name/run.py              # recompute and redraw
python -B experiments/NN-name/run.py --plot-only  # redraw from results/NN-name/tables/
python -B experiments/flowcharts.py                # redraw every process flow chart
```

Every experiment has `results/NN-name/figures/process.png`, a flow chart of its process (in the
spirit of AlphaFold's architecture figure): box color is the step type, a dashed frame with a
return arrow is a repeated block, and each branch ends in the files it writes.

## Index

| Experiment | Question | Answer |
|---|---|---|
| [01-graph-structure](01-graph-structure/README.md) | What do triangles and connectivity say, and how do the baselines fit? | Flagged edges track the wrong-distance rate; baselines leave far too many edges unfit |
| [02-outlier-ensemble](02-outlier-ensemble/README.md) | Do several detectors beat one? | Yes, on edges too long to be correct |
| [03-weight-sweep](03-weight-sweep/README.md) | Do the weight floor, power, and cycle count matter? | Barely |
| [04-recycling-ablation](04-recycling-ablation/README.md) | Which part of trust_recycle helps? | The trusted MDS start, not the weighted cycles |
| [05-milestone2-benchmark](05-milestone2-benchmark/README.md) | Do the new solvers beat the baselines as graded? | trusted_mds_lm beats both on every B-D instance at 20 s |
| [06-fold-strain](06-fold-strain/README.md) | Where are the remaining errors? | Regional on C and B, scattered on D |
| [07-a-optimality](07-a-optimality/README.md) | Can type A still improve? | No: we already reach the best of 300 restarts |
| [08-edge-pruning](08-edge-pruning/README.md) | Does removing suspect edges during the optimization help, without the trusted start? | A little from x0 (about 2%), not from MDS; re-scoring rounds are unstable |
