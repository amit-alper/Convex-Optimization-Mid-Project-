"""Small helpers shared by the experiment scripts that do not use experiments/common.py.

They load nothing heavy (no plotting), so timing and memory studies can import them freely.
"""

import csv

from experiments.pipelines.paths import COURSE


def load_public(name):
    """The course's public instance NAME (for example "B_1"), as problem.load returns it."""
    import problem  # course_package/problem.py; callers put course_package/ on the path

    return problem.load(COURSE / "public" / f"{name}.npz")


def write_csv(path, rows):
    """Write rows (dicts with the same keys) to a new CSV file; refuse to overwrite one, write nothing for no rows."""
    if not rows:
        return
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
