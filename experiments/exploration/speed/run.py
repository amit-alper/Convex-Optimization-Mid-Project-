"""06 Speed at 5 s: would a faster solver pay off on the 5 s budget?

Nothing graded changes. Three parts:
  speedup    the reviewed 5 s solver with every time setting x N (N = 0.5 to 4), 5 repeats,
             on B, C, D _1 to _3; compared with the reviewed 20 s solver from experiment 05
  speedup20  the same emulation for the reviewed 20 s solver (N = 0.5, 0.75, 1, 1.5, 2), 3 repeats
  course     the reviewed solver through the course runner at 5 s and 20 s, and 20 probes of C_3

    python -B experiments/exploration/speed/run.py              # all parts as recorded, about 90 minutes, quiet machine
    python -B experiments/exploration/speed/run.py --only speedup
    python -B experiments/exploration/speed/run.py --plot-only"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.common import run_parts  # noqa: E402

if __name__ == "__main__":
    run_parts(__file__, ["speedup", "speedup20", "course"])
