"""Shared helpers for the M1 parts (not a part): the generated suite and fresh-process probe runs."""

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
INSTANCES = ROOT / "results" / HERE.parent.name / HERE.name / "instances"
MANIFEST = ROOT / "results" / HERE.parent.name / HERE.name / "tables" / "manifest.csv"
FAMILY_ORDER = ("A", "B", "C", "D", "H0", "H1", "H3", "H5")


def config_of(name):
    """'C-5000-s1' -> ('C-5000', 'C', 5000, 1)."""
    config, seed = name.rsplit("-s", 1)
    family, n = config.rsplit("-", 1)
    return config, family, int(n), int(seed)


def suite_names(prefixes=None):
    """Instance names from the generate part's manifest, optionally only those starting with a prefix."""
    import csv
    with open(MANIFEST, newline="", encoding="utf-8") as handle:
        names = [row["name"] for row in csv.DictReader(handle)]
    missing = [n for n in names if not (INSTANCES / f"{n}.npz").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} instances missing: run the generate part first")
    if prefixes:
        names = [n for n in names if any(n.startswith(p) for p in prefixes)]
    return names


def sort_key(config):
    family, n = config.rsplit("-", 1)
    return FAMILY_ORDER.index(family), int(n)


def run_probe(name, budget, factor=1.0):
    """probe.py on one suite instance in a fresh process; its JSON result."""
    command = [sys.executable, "-B", str(HERE / "probe.py"), str(INSTANCES / f"{name}.npz"), str(budget),
               "--factor", str(factor)]
    done = subprocess.run(command, capture_output=True, text=True, cwd=ROOT)
    if done.returncode != 0:
        raise RuntimeError(f"probe failed on {name} at {budget} s x{factor}:\n{done.stderr[-2000:]}")
    return json.loads(done.stdout.strip().splitlines()[-1])
