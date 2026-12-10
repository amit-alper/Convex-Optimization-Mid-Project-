"""Trust track: detect wrong distances, start from trusted MDS

Our first solver line, solvers/trusted_mds_lm.py: flag suspect distances, build a trusted MDS start,
then LM on the official objective. It was later replaced by GNC
(solvers/gnc_v5_lbfgsb_combined_lifting.py, the final solver), so every result here is about
trusted_mds_lm and its variants, not the final solver. The final solver's benchmark against the
baselines is docs/benchmarks/final-4944b15/REPORT.md.

Parts (each also runs alone with --only PART), in run order:
  graph_structure        (was experiment 01)
  outlier_ensemble       (was experiment 01)
  trusted_mds_benchmark  (was experiment 03)
  fold_strain            (was experiment 03)
  weight_sweep           (was experiment 02)
  recycling              (was experiment 02)
  edge_pruning           (was experiment 02)
  a_optimality           (was experiment 04)

    python -B experiments/exploration/trust-track/run.py              # all parts
    python -B experiments/exploration/trust-track/run.py --plot-only  # redraw from results/exploration/trust-track/tables/
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.common import run_parts  # noqa: E402

PARTS = ("graph_structure", "outlier_ensemble", "trusted_mds_benchmark", "fold_strain", "weight_sweep", "recycling", "edge_pruning", "a_optimality")

if __name__ == "__main__":
    run_parts(__file__, PARTS)
