"""Build the course submission zip: project_<group>_localization.zip.

Packs every file tracked by Git (working-tree contents), except the course package and its
instances, the course handouts, the third-party papers and the experiment and evaluation outputs
(results/ and evaluation/results/). From docs/ it packs only the
final-results CSVs and plots listed in DOCS_INCLUDED (no Markdown). The handout asks for solver.py, the
files it imports, requirements.txt, the experiment code, and slides.pdf.

    python -B -m pipelines.build_submission GROUP [--slides path/to/slides.pdf] [--output DIR]

The zip is written outside the repository by default (to the parent folder of the checkout).
"""

import argparse
import subprocess
import sys
import zipfile
from pathlib import Path

from pipelines.paths import ROOT

EXCLUDED_PREFIXES = ("course_package/", "papers/", "results/", "evaluation/results/")
EXCLUDED_FILES = {"Project_handout.pdf", "project handout full.pdf"}
REQUIRED = ("solver.py", "requirements.txt", "solvers/final/combined_solver.py")

# From docs/, only final results go into the zip: CSVs and plots, no write-ups.
# Folder -> file suffixes taken from that folder (not its subfolders).
DOCS_INCLUDED = {
    "docs/benchmarks/final-4944b15": (".csv",),
    "docs/benchmarks/final-4944b15/plots": (".png", ".pdf"),
    "docs/figures": (".png",),
    "docs/viewers": (".csv",),
}
DOCS_EXCLUDED_FILES = {f"docs/figures/gnc_v5-vs-baselines-{k}_1-long.png" for k in "ABCD"}


def tracked_files():
    out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True).stdout
    return [p for p in out.decode("utf-8").split("\0") if p]


def docs_included(p):
    folder, _, name = p.rpartition("/")
    return name.endswith(DOCS_INCLUDED.get(folder, ())) and p not in DOCS_EXCLUDED_FILES


def selected_files():
    return [p for p in tracked_files()
            if not p.startswith(EXCLUDED_PREFIXES) and p not in EXCLUDED_FILES
            and (not p.startswith("docs/") or docs_included(p)) and (ROOT / p).is_file()]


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
