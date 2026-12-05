"""06 Speed at 5 s: would a faster solver pay off on the 5 s budget?

Nothing graded changes. One part:
  speedup   the reviewed 5 s solver with every time setting x N (N = 1, 1.25, 1.5, 2, 4), 5 repeats,
            on B, C, D _1 to _3; compared with the reviewed 20 s solver from experiment 05

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/06-speed-at-5s/run.py   # about 30 minutes
    python -B experiments/06-speed-at-5s/run.py --plot-only
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.common import run_parts  # noqa: E402

if __name__ == "__main__":
    run_parts(__file__, ["speedup", "speedup20", "course"])
