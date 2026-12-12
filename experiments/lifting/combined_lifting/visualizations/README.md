# Fresh optimization trajectories at `d2540fb`

The solver captures use `d2540fb` from `feature/optimization-visualizations`. All selected solver runs executed sequentially on logical CPU 2 with one numerical-library thread and seed 0. The 57 focused tests passed before recording. The six B_1 traces were recorded again after an archive check shared the pinned CPU during the initial B_1 batch. The viewers use the later B_1 traces.

## Open the viewers

The local directory is `/tmp/opt-optimization-visualizations/results/fresh-d2540fb/viewers`. The filenames below are relative to that directory.

| Instance | Three solvers at 5 s | Three solvers at 20 s | Combined solver at 5 s and 20 s | Dedicated 3D playback |
|---|---|---|---|---|
| B_1 | `B_1-5s-comparison.html` | `B_1-20s-comparison.html` | `B_1-combined-5s-vs-20s.html` | In the combined views |
| C_1 | `C_1-5s-comparison.html` | `C_1-20s-comparison.html` | `C_1-combined-5s-vs-20s.html` | In the combined views |
| D_1 | `D_1-5s-comparison.html` | `D_1-20s-comparison.html` | `D_1-combined-5s-vs-20s.html` | `D_1-second-lift.html` |
| B_3 | — | — | `B_3-combined-5s-vs-20s.html` | `B_3-second-lift.html` |

Open the folder from a WSL shell.

```bash
dir=/tmp/opt-optimization-visualizations/results/fresh-d2540fb/viewers
explorer.exe "$(wslpath -w "$dir")"
```

Open individual files in the Windows default browser from PowerShell. Use any filename from the table in the same command.

```powershell
$viewers = '\\wsl.localhost\Ubuntu\tmp\opt-optimization-visualizations\results\fresh-d2540fb\viewers'
Start-Process -FilePath (Join-Path $viewers 'D_1-second-lift.html')
Start-Process -FilePath (Join-Path $viewers 'B_3-second-lift.html')
Start-Process -FilePath (Join-Path $viewers 'B_1-20s-comparison.html')
```

Use the shared playhead to compare the layouts and objective curves. Use the stage selector in the 3D panel to jump to **Attempt 2 · Curvature analysis** or **Attempt 2 · Bounded 3D lift**. In a budget comparison, select the **20 s diagnostic** trajectory in the 3D panel to inspect the long path. Drag the scene to orbit the sensor positions and fixed, zero-height anchors.

The playback review regenerated all 12 HTML files from the saved NPZs with byte-identical embedded trajectory data. The lifted chart keeps the historical curve visible during planar stages and highlights the current sample only for a displayed 3D frame. The selector returns to **Choose a stage** after a jump so the same stage remains selectable after manual seeking. The viewer manifest records the regenerated files' hashes.

Run the JavaScript playback regressions and exercise the 12 local files with Node.js 22.

```bash
TRAJECTORY_VIEWERS_DIR=results/fresh-d2540fb/viewers node tests/test_trajectory_viewer.js
```

## Captured outcomes

The long captures on D_1 and B_3 show both full lifting attempts through curvature analysis, bounded lifting, `h/2`, `h/8`, planar recovery and retention. Both shortened captures show one attempt.

| Instance | Second attempt first–last recorded time | 3D samples | Planar recovery samples | Official planar objective before → retained | Reduction |
|---|---:|---:|---:|---:|---:|
| D_1 | 7.433–10.996 s | 80 | 12 | 4.272831871e−5 → 4.265487577e−5 | 0.1719% |
| B_3 | 11.122–16.396 s | 82 | 14 | 3.234325600e−6 → 3.205496470e−6 | 0.8913% |

The 20-second B_1 capture also retained a second improvement. The C_1 second attempt ran through recovery and kept the first attempt's planar incumbent. The combined-path comparison files show these final objectives and last recorded times.

| Instance | 5 s final planar objective | 5 s last snapshot | 20 s final planar objective | 20 s last snapshot |
|---|---:|---:|---:|---:|
| B_1 | 3.643398426e−6 | 4.225 s | 3.614061738e−6 | 16.980 s |
| C_1 | 1.269274692e−5 | 4.224 s | 1.262502489e−5 | 16.980 s |
| D_1 | 4.266598527e−5 | 4.225 s | 4.265487577e−5 | 10.996 s |
| B_3 | 3.225916203e−6 | 4.224 s | 3.205496470e−6 | 16.396 s |

The audit checked all 20 traces for feasible planar snapshots, fixed anchors during lifting, and matching final times and planar objectives in the 12 self-contained HTML files. The HTML and NPZ payloads are local outputs. The checked-in manifests record their exact names, sample counts and hashes. [Traces](traces.csv) · [Attempts](attempts.csv) · [Viewers](viewers.csv)

## Recorded time and instrumentation

Every timeline in this directory comes from the elapsed timestamps in the fresh NPZs. Time is measured on the solver's clock for each independent run. The viewer holds the last recorded snapshot until the next one and plots scores from the recorded geometry. The earlier archived 3D preview is a separate artifact with elapsed times reconstructed from stage durations.

The main track contains selected planar offers and the final returned point. The lifting track includes sampled best 3D positions within a stage, both height reductions, planar recovery candidates, and the retained result for each attempt. The lifted chart evaluates 3D distance loss. The planar chart uses the official projected objective. A planar recovery candidate is shown in the lifting panel before the solver validates and retains an improvement.

Recording copies and checks coordinate arrays and updates stage metadata inside the solver's wall-clock budget. This can alter how many optimizer evaluations fit before a cutoff. NPZ compression, objective rescoring, and HTML rendering occur after the solver returns. The elapsed timestamps describe the instrumented executions and the last recorded time can precede the actual return. These traces serve playback and diagnosis. Official runner timings and rankings require uninstrumented runs.

The combined solver's 5-second route reserves a single fused short lift. Its 20-second route uses the reviewed long-lift policy and separate planar evaluation, with a second attempt subject to the first result and remaining budget. The budget comparisons show both policy paths.

## Reproduce

Run from the repository root. The trace collection below was run at `d2540fb`. To regenerate playback from the existing traces, set `out=results/fresh-d2540fb` and `viewer_out` to a fresh directory, then run only the `visualization.render_trace` loops. These commands use the available virtual environment from the original repository checkout. Use your project virtual environment instead if installed in this worktree.

```bash
source experiments/polish/lbfgsb_polish/environment.sh
export POLISH_CPU=2 PYTHONPATH="$PYTHONPATH:$PWD/tests"
runner=/home/liam0/Convex-Optimization-Mid-Project-/.venv/bin/python
run_trace_python() { taskset -c "$POLISH_CPU" "$runner" -B "$@"; }

run_trace_python -m unittest -q test_optimization_trajectories test_convergence_trace \
  test_trace_diagnostics test_combined_lifting test_repeated_lifting test_lifting_integration \
  test_lifting_continuation test_dimension_lifting test_short_lifting test_fused_edge_evaluation \
  test_gnc_v5.BudgetTests

out=results/fresh-repeat
viewer_out="$out/viewers"
mkdir -p "$out/traces" "$viewer_out"
combined=gnc_v5_lbfgsb_combined_lifting
record() {
  run_trace_python -m experiments.pipelines.record_trace "$1.npz" "solvers/$2.py" --run "$3" --record-only \
    --output "$out/traces/$1-$2-$3.npz"
}
record D_1 "$combined" long
record B_3 "$combined" long
record_three_paths() {
  local instance=$1 budget solver
  for budget in short long; do
    for solver in gnc_v5 gnc_v5_lbfgsb "$combined"; do
      if [ "$instance/$solver/$budget" != "D_1/$combined/long" ]; then
        record "$instance" "$solver" "$budget"
      fi
    done
  done
}
record_three_paths C_1
record_three_paths D_1
record B_3 "$combined" short
record_three_paths B_1

for instance in B_1 C_1 D_1; do
  for budget in short long; do
    seconds=5
    if [ "$budget" = long ]; then seconds=20; fi
    run_trace_python -m visualization.render_trace \
      "$out/traces/$instance-gnc_v5-$budget.npz" \
      "$out/traces/$instance-gnc_v5_lbfgsb-$budget.npz" \
      "$out/traces/$instance-$combined-$budget.npz" \
      --output "$viewer_out/$instance-${seconds}s-comparison.html"
  done
done
for instance in B_1 C_1 D_1 B_3; do
  run_trace_python -m visualization.render_trace \
    "$out/traces/$instance-$combined-short.npz" "$out/traces/$instance-$combined-long.npz" \
    --output "$viewer_out/$instance-combined-5s-vs-20s.html"
done
for instance in D_1 B_3; do
  run_trace_python -m visualization.render_trace "$out/traces/$instance-$combined-long.npz" \
    --interactive --output "$viewer_out/$instance-second-lift.html"
done
```
