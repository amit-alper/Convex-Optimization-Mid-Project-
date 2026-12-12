"""01 Graph structure and outliers: what do the measured distances say about wrong edges?

Parts (each also runs alone with --only PART):
  graph_structure    triangle flags, connectivity, trilateration, baseline fit (about 3 minutes)
  outlier_ensemble   the detector ensemble and its recall on too-long edges (seconds)

    python -B experiments/graph-and-outliers/01-graph-and-outliers/run.py              # all parts
    python -B experiments/graph-and-outliers/01-graph-and-outliers/run.py --plot-only  # redraw from results/graph-and-outliers/01-graph-and-outliers/tables/
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.common import run_parts  # noqa: E402

PARTS = ("graph_structure", "outlier_ensemble")

if __name__ == "__main__":
    run_parts(__file__, PARTS)
