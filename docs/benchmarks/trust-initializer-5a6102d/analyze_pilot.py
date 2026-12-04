"""Build paired summaries and unpack the measured stage and lift durations."""

import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path.cwd()))
from pipelines.paths import COURSE

sys.path.insert(0, str(COURSE))
from common.points import matches_or_beats


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def pair_rows(path):
    pairs = {}
    for row in csv_rows(path):
        key = row["instance"], row["run"]
        arms = pairs.setdefault(key, {})
        assert row["arm"] not in arms, (path, key, row["arm"])
        arms[row["arm"]] = row
    assert all(set(arms) == {"reviewed", "trust"} for arms in pairs.values())
    return pairs


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def percentage_change(reviewed, trust):
    if reviewed and trust and float(reviewed) > 0:
        return 100 * (float(trust) / float(reviewed) - 1)
    return None


def outcome(reviewed, trust):
    a, b = reviewed["objective"], trust["objective"]
    if not a or not b:
        return "invalid-return"
    a, b = float(a), float(b)
    if not matches_or_beats(b, a):
        return "regression"
    if not matches_or_beats(a, b):
        return "improvement"
    return "tie"


def runtime_rows(details):
    for trace in details:
        trial = {name: trace[name] for name in ("instance", "run", "budget_s", "order", "arm", "solver", "seed")}
        for call in trace["stage_calls"]:
            yield dict(**trial, attempt=None, stage=call["stage"], runtime_s=call["runtime_s"],
                       entry_s=call["started_s"], deadline_s=call["deadline_s"], status=None)
        lifting = trace.get("lifting", {})
        for attempt, report in enumerate((lifting, lifting.get("second_attempt", {})), 1):
            if not report:
                continue
            yield dict(**trial, attempt=attempt, stage="lift attempt", runtime_s=report.get("elapsed_s"),
                       entry_s=report.get("entry_s"), deadline_s=None, status=report.get("status"))
            for name in ("setup", "curvature", "lift", "validation"):
                if name + "_s" in report:
                    yield dict(**trial, attempt=attempt, stage=name, runtime_s=report[name + "_s"],
                               entry_s=None, deadline_s=None, status=report.get(name + "_stop"))
            for recovery in report.get("recovery", []):
                yield dict(**trial, attempt=attempt, stage=recovery["stage"], runtime_s=recovery["runtime_s"],
                           entry_s=None, deadline_s=None, status=recovery["stop"])


def summarize(directory):
    course = pair_rows(directory / "course.csv")
    stages = pair_rows(directory / "stages.csv")
    assert len(course) == 8 and course.keys() == stages.keys()
    reverse_csv = directory / "course-reverse.csv"
    repeats = pair_rows(reverse_csv) if reverse_csv.exists() else {}
    assert repeats.keys() <= course.keys()
    rows = []
    for key, official in course.items():
        diagnostics = stages[key]
        repeat = repeats.get(key)
        row = dict(instance=key[0], run=key[1], budget_s=official["reviewed"]["budget_s"])
        for arm in ("reviewed", "trust"):
            for field in ("objective", "runtime_s", "status", "feasible", "violation"):
                row[f"course_{arm}_{field}"] = official[arm][field]
                row[f"reverse_{arm}_{field}"] = repeat[arm][field] if repeat else None
            for field in ("initialization_method", "init_offer", "init_scored_s", "init_objective",
                          "warmup_objective", "gnc_objective", "polish_lm_objective", "polish_lbfgsb_objective",
                          "upstream_best_objective", "lift1_status", "lift1_gain_pct",
                          "lift2_status", "lift2_gain_pct", "objective", "runtime_s", "status", "feasible"):
                row[f"diagnostic_{arm}_{field}"] = diagnostics[arm][field]
        row["course_delta_pct"] = percentage_change(official["reviewed"]["objective"], official["trust"]["objective"])
        row["course_outcome"] = outcome(official["reviewed"], official["trust"])
        row["reverse_delta_pct"] = (
            percentage_change(repeat["reviewed"]["objective"], repeat["trust"]["objective"]) if repeat else None
        )
        row["reverse_outcome"] = outcome(repeat["reviewed"], repeat["trust"]) if repeat else None
        row["init_delta_pct"] = percentage_change(diagnostics["reviewed"]["init_objective"],
                                                  diagnostics["trust"]["init_objective"])
        rows.append(row)
    write_csv(directory / "paired-results.csv", rows)

    for stem in ("stages", "stages-reverse"):
        raw = directory / f"{stem}.jsonl"
        if raw.exists():
            details = [json.loads(line) for line in raw.read_text(encoding="utf-8").splitlines()]
            write_csv(directory / f"{stem}-runtimes.csv", list(runtime_rows(details)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    summarize(parser.parse_args().directory)
