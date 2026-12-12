# L-BFGS-B final polishing experiment

The experimental entry point in [gnc_v5_lbfgsb.py](../../../solvers/final/lbfgsb_polish.py) reuses the original recipe at `3153ccd` and replaces its last stage. SciPy L-BFGS-B uses the analytical gradient and box bounds on the free coordinates. The solver reserves time for finalization and publishes the best on-time feasible score directly to the budget. A gradient that overruns the cutoff does not discard an objective evaluation already completed in time.

## Findings

Each isolated comparison used the same saved coordinates from the original 20 s recipe's handoff to BB-PGD. The comparison tracks the best feasible graded objective evaluated before the cutoff. It grades weighted LM trials from their computed residuals and uses the objective values already computed by BB-PGD and L-BFGS-B. Optimizer log intervals do not affect this comparison.

At 1 s and 15 s, L-BFGS-B lowered the B_1 objective by 0.162% and 0.148% compared with BB-PGD. C_1 and D_1 stayed within the course's 0.01% tie tolerance. With 15 s available, L-BFGS-B took 0.65–1.07 s and used 401–614 gradient calls. BB-PGD took 14.19–15.00 s and used 8,475–12,354. Weighted LM restarts improved the handoff objective by at most 0.00245%.

On C_1, the 60 s trial gave BB-PGD another 10,230 gradient calls compared with 15 s and reduced its objective by only `2.2e-16`. L-BFGS-B returned the same score at both budgets in about 1.1 s. A tighter L-BFGS-B stopping criterion took 3.56 s and reduced that score by only `9.4e-14`.

| Instance | Official objective reduction at 5 s | Official objective reduction at 20 s | Official 20 s runtime, BB-PGD → L-BFGS-B |
|---|---:|---:|---:|
| A_1 | Tie | Tie | 0.043 → 0.021 s |
| B_1 | 0.0706% | 0.1479% | 17.00 → 4.74 s |
| C_1 | 0.00506% | 0.000019% | 17.00 → 6.30 s |
| D_1 | 0.00162% | 0.000465% | 17.00 → 3.80 s |

All 16 official trials returned on time. C_1 took essentially the same time with either final polisher at 5 s. Peak resident memory increased by 12.7–19.1 MiB. The comparisons used one seed-0 trial per configuration on logical CPU 2 under WSL2. Five isolated BB-PGD returns exceeded the polishing cutoff by 1.1–5.6 ms. The isolated comparison includes only feasible evaluations completed before the cutoff.

## Reproduce

Run from the repository root on Linux or WSL with `.venv` and the dependencies in `requirements.txt`. The shell helper pins every run to one logical CPU and limits math libraries to one thread. Set `POLISH_CPU` before running the commands if logical CPU 2 is unavailable.

```bash
scripts=experiments/polish/lbfgsb_polish
source "$scripts/environment.sh"
mkdir -p results
output=$(mktemp -d "$PWD/results/lbfgsb-polish.XXXXXX")

run_python "$scripts/capture_starts.py" "$output/starts"
run_python "$scripts/polish_benchmark.py" "$output/starts" "$output"
run_python "$scripts/plot_convergence.py" "$output"
run_python "$scripts/polish_benchmark.py" "$output/starts" "$output/c1-tight" --tight-c1
run_python -m experiments.pipelines.benchmark solvers/final/gnc_pipeline.py solvers/final/lbfgsb_polish.py \
  --only A_1.npz B_1.npz C_1.npz D_1.npz --run both --output "$output/official-pipeline.csv"
run_python -m unittest discover -s tests -v
```

The capture script uses the original solver. Its time-dependent stages can produce slightly different handoffs on another run, and all methods in one isolated comparison reuse the same captured arrays. The benchmark writes runtime, in-budget objective, returned objective, and evaluation counts to `polish-trials.csv`. The plots use the timestamped improvements in `polish-evaluations.csv`. Generated files live under the ignored `results/` directory.
