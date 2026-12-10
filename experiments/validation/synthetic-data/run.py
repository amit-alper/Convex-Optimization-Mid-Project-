"""07 Synthetic data: can we generate networks like the hidden ones, and how does our solver scale on them?

Parts (each also runs alone with --only PART):
  M0, the generator:
  measurement_model  how the public instances were made, read off their distances (under a minute)
  fingerprint        public instances against synthetic twins under four noise models (about a minute)
  objective_level    reviewed solver at 5 s on public instances and twins (about 4 minutes)
  generate           the instance suite for the next milestones, with a manifest (about a minute)
  M1, runtime and scaling (timing-sensitive: run from Windows Terminal on a quiet machine):
  scaling            course runner at 5 s and 20 s on every suite instance (about 30 minutes)
  stages             when each stage ends, seed 0 of every suite configuration (about 9 minutes)
  slow_machine       the 5 s solver emulated 2x slower and 2x faster (about 12 minutes)
  M2, accuracy against the true positions:
  accuracy           B, C, D: reviewed solver against starts at the truth; what kind of error (about 5 minutes)

    python -B experiments/validation/synthetic-data/run.py              # all parts
    python -B experiments/validation/synthetic-data/run.py --only generate scaling stages slow_machine --fresh   # M1 as recorded
    python -B experiments/validation/synthetic-data/run.py --plot-only  # redraw from results/validation/synthetic-data/tables/
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.common import run_parts  # noqa: E402

PARTS = ("measurement_model", "fingerprint", "objective_level", "generate", "scaling", "stages", "slow_machine",
         "accuracy")

if __name__ == "__main__":
    run_parts(__file__, PARTS)
