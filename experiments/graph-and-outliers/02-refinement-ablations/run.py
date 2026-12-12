"""02 Refinement ablations: do edge weights, recycling, or pruning improve on the start?

Parts (each also runs alone with --only PART):
  weight_sweep   weight floor, power, and cycle count of trust_recycle (about 1.5 minutes)
  recycling      trusted start vs weighted cycles, four pipelines (about 3 minutes)
  edge_pruning   removing suspect edges during LM, from x0 and MDS (about 5 minutes)

Run with OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 to match the grader's single thread.

    python -B experiments/graph-and-outliers/02-refinement-ablations/run.py              # all parts
    python -B experiments/graph-and-outliers/02-refinement-ablations/run.py --plot-only  # redraw from results/graph-and-outliers/02-refinement-ablations/tables/
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.common import run_parts  # noqa: E402

PARTS = ("weight_sweep", "recycling", "edge_pruning")

if __name__ == "__main__":
    run_parts(__file__, PARTS)
