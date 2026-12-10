"""Better starts: can a different start beat the final solver's?

Starting points tried in place of the final solver's own start, on the public and synthetic
instances. None passed the decision rules fixed before each run, so the final solver keeps its
start. start_scan reads the synthetic suite of validation/synthetic-data.

Parts (each also runs alone with --only PART), in run order:
  start_scan             (was experiment 08)
  landmark_scan          (was experiment 08)
  choice                 (was experiment 09)
  course                 (was experiment 09)

    python -B experiments/exploration/better-starts/run.py              # all parts
    python -B experiments/exploration/better-starts/run.py --plot-only  # redraw from results/exploration/better-starts/tables/
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.common import run_parts  # noqa: E402

PARTS = ("start_scan", "landmark_scan", "choice", "course")

if __name__ == "__main__":
    run_parts(__file__, PARTS)
