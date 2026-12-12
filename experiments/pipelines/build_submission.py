"""Build the course submission zip: project_<group>_localization.zip.

Packs every file tracked by Git (working-tree contents), except the course package and its
instances, the course handouts, the third-party papers, the experiment outputs (results/), docs/,
examples/, tests/, the Git config files (.gitignore, .gitattributes) and every Markdown file.
From evaluation/results/ it packs the final evaluation of the submitted solver against the
baselines (objective against time, loss curves, time and memory tables and figures), without the raw trace snapshots, the cluster logs or the archived older benchmark.
The handout asks for solver.py, the files it imports, requirements.txt, the experiment code, and slides.pdf.

    python -B -m experiments.pipelines.build_submission GROUP [--slides path/to/slides.pdf] [--output DIR]

The zip is written outside the repository by default (to the parent folder of the checkout).
"""

import argparse
import subprocess
import sys
import zipfile
from pathlib import Path

from experiments.pipelines.paths import ROOT

EXCLUDED_PREFIXES = ("course_package/", "papers/", "results/", "docs/", "examples/", "tests/",
                     "evaluation/results/logs/", "evaluation/results/archive-")
EXCLUDED_FOLDERS = ("/traces/",)   # raw per-iteration snapshots (about 260 MB); the CSVs and figures hold the results
EXCLUDED_FILES = {"Project_handout.pdf", "project handout full.pdf", ".gitignore", ".gitattributes"}
EXCLUDED_SUFFIXES = (".md",)
REQUIRED = ("solver.py", "requirements.txt", "solvers/final/combined_solver.py")


def tracked_files():
    out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True).stdout
    return [p for p in out.decode("utf-8").split("\0") if p]


def selected_files():
    return [p for p in tracked_files()
            if not p.startswith(EXCLUDED_PREFIXES) and p not in EXCLUDED_FILES
            and not p.endswith(EXCLUDED_SUFFIXES) and not any(f in p for f in EXCLUDED_FOLDERS)
            and (ROOT / p).is_file()]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("group", help="group number in Moodle")
    parser.add_argument("--slides", type=Path, help="slides PDF, stored in the zip as slides.pdf")
    parser.add_argument("--output", type=Path, default=ROOT.parent, help="folder for the zip")
    args = parser.parse_args()

    files = selected_files()
    missing = [p for p in REQUIRED if p not in files]
    if missing:
        sys.exit(f"missing required tracked files: {missing}")

    zip_path = args.output / f"project_{args.group}_localization.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in files:
            zf.write(ROOT / p, p)
        if args.slides:
            zf.write(args.slides, "slides.pdf")
    print(f"{zip_path}: {len(files) + bool(args.slides)} files")
    if not args.slides:
        print("warning: no --slides given; the handout requires slides.pdf in the zip")


if __name__ == "__main__":
    main()
