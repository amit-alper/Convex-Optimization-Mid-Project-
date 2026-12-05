"""07 Synthetic data: can we generate networks like the hidden ones, with true positions?

Parts (each also runs alone with --only PART):
  measurement_model  how the public instances were made, read off their distances (under a minute)
  fingerprint        public instances against synthetic twins under four noise models (about a minute)
  objective_level    reviewed solver at 5 s on public instances and twins (about 4 minutes)
  generate           the instance suite for the next milestones, with a manifest (about a minute)

    python -B experiments/07-synthetic-data/run.py              # all parts
    python -B experiments/07-synthetic-data/run.py --plot-only  # redraw from results/07-synthetic-data/tables/
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.common import run_parts  # noqa: E402

PARTS = ("measurement_model", "fingerprint", "objective_level", "generate")

if __name__ == "__main__":
    run_parts(__file__, PARTS)
