"""03 Benchmark and layouts: run exactly as graded, do we beat both baselines, and where are the errors?

Parts (each also runs alone with --only PART):
  benchmark     all solvers on all instances at 5 s and 20 s, plus layouts (about 30 minutes;
                --skip-benchmark redoes only the layouts)
  fold_strain   where trusted edges stay unfit at our final points (about 1.5 minutes)

    python -B experiments/starts/03-benchmark-and-layouts/run.py              # all parts
    python -B experiments/starts/03-benchmark-and-layouts/run.py --plot-only  # redraw from results/starts/03-benchmark-and-layouts/tables/
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.common import run_parts  # noqa: E402

PARTS = ("benchmark", "fold_strain")

if __name__ == "__main__":
    run_parts(__file__, PARTS)
