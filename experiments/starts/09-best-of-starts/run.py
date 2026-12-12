"""09 Best of two starts: does keeping the better of the reviewed start and trusted MDS (after warm-up) beat
the reviewed solver on the public instances?

Parts (each also runs alone with --only PART):
  choice   the arm once per Huber instance at 5 s and 20 s: which start it keeps and what the
           second start costs (about 4 minutes)
  course   reviewed against the arm through the course runner, 9 Huber instances, 20 s, 5 passes
           (about 35 minutes)

    python -B experiments/starts/09-best-of-starts/run.py              # all parts
    python -B experiments/starts/09-best-of-starts/run.py --plot-only  # redraw from results/starts/09-best-of-starts/tables/
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.common import run_parts  # noqa: E402

PARTS = ("choice", "course")

if __name__ == "__main__":
    run_parts(__file__, PARTS)
