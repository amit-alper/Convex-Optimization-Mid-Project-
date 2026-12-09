"""10 No LM polish: does the reviewed solver do as well or better without its LM polish step?

Parts (each also runs alone with --only PART):
  probe    each arm once per instance and budget, outside the course runner: when the upstream
           ends, when lifting starts, what each lift gains (about 8 minutes)
  course   reviewed against the arm through the course runner, 12 public instances, 5 s and 20 s,
           5 passes (about 35 minutes)

    python -B experiments/10-no-lm-polish/run.py              # all parts
    python -B experiments/10-no-lm-polish/run.py --plot-only  # redraw from results/10-no-lm-polish/tables/
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.common import run_parts  # noqa: E402

PARTS = ("probe", "course")

if __name__ == "__main__":
    run_parts(__file__, PARTS)
