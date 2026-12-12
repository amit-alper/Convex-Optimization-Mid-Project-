"""08 Start ideas: can a different start close the B and C gaps found on synthetic networks (experiment 07)?

Parts (each also runs alone with --only PART):
  start_scan   the reviewed solver with each start we already have, on 07's accuracy instances,
               both noise models, 5 s (about 25 minutes)
  landmark_scan  trusted MDS with shortest paths from 400 landmarks, against the reviewed start, on the
               same instances (about 9 minutes)

    python -B experiments/starts/08-start-ideas/run.py              # all parts
    python -B experiments/starts/08-start-ideas/run.py --plot-only  # redraw from results/starts/08-start-ideas/tables/
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.common import run_parts  # noqa: E402

PARTS = ("start_scan", "landmark_scan")

if __name__ == "__main__":
    run_parts(__file__, PARTS)
