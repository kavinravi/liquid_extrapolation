"""Apply the already recorded 52-label designs to both members of each certified pair."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts.compare import write_csv
from scripts.identify_rounded import COHORTS, measure
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import configure, file_hash, write_json


def rows(folder, name):
    path = folder / name
    if file_hash(path) != json.loads((folder / "manifest.json").read_text())["files"][name]:
        raise ValueError(f"Table changed in {folder}")
    with path.open() as f:
        return list(csv.DictReader(f))


def run(name):
    configure()
    out = OUT / (name + "_probes")
    out.mkdir(exist_ok=False)
    original = OUT / (name + "_twins")
    follow = OUT / (name + "_recheck")
    inputs = [OUT / "excitation/observations.csv", original / "scores.csv"]
    certified = {}
    if (follow / "attempts.csv").exists():
        inputs.append(follow / "attempts.csv")
        certified = {
            r["seed"]: r for r in rows(follow, "attempts.csv") if r.get("certified") == "True"
        }
    trials = defaultdict(list)
    for row in rows(OUT / "excitation", "observations.csv"):
        if row["cohort"] == name:
            trials[row["seed"], row["sensor"], row["active"], int(row["trial"])].append(row)
    predictions, totals = [], []
    for r in rows(original, "scores.csv"):
        seed = r["seed"]
        if r["certified"] != "True" and seed not in certified:
            continue
        d, g, eta = (float(r[k]) for k in ("d", "g", "eta"))
        other = float(certified.get(seed, r)["alternate"])
        for station in ("ideal", "native"):
            for active in ("False", "True"):
                count = 0
                differences = []
                for i in range(12):
                    trace = trials[seed, station, active, i]
                    x = np.array(
                        [[float(row[k]) for k in ("pulse", "mode", "duration")] for row in trace],
                        np.float32,
                    )
                    a, b = (measure((d, t, eta), x, station == "ideal") for t in (g, other))
                    if not np.array_equal(a, [float(row["y"]) for row in trace]):
                        raise ArithmeticError("Input replay changed")
                    for j, (left, right) in enumerate(zip(a, b, strict=True)):
                        if left != right:
                            differences.append((i, j))
                        predictions.append(
                            dict(
                                seed=seed,
                                sensor=station,
                                active=active,
                                trial=i,
                                step=j,
                                first=left.item(),
                                second=right.item(),
                            )
                        )
                    count += len(a)
                if count != 52:
                    raise ValueError("Unexpected measurement count")
                totals.append(
                    dict(
                        seed=seed,
                        sensor=station,
                        active=active,
                        differences=len(differences),
                        first_trial=differences[0][0] if differences else None,
                    )
                )
    write_csv(out / "measurements.csv", predictions)
    write_csv(out / "scores.csv", totals)
    sources = [
        Path(__file__),
        ROOT / "scripts/identify_rounded.py",
        ROOT / "notes/excitation_bound.md",
        *inputs,
    ]
    write_json(
        out / "manifest.json",
        dict(
            sources={str(p.relative_to(ROOT)): file_hash(p) for p in sources},
            files={p.name: file_hash(p) for p in out.glob("*.csv")},
        ),
    )
    for station in ("ideal", "native"):
        for active in ("False", "True"):
            group = [r for r in totals if r["sensor"] == station and r["active"] == active]
            print(station, active, sum(r["differences"] > 0 for r in group), len(group))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=COHORTS)
    run(parser.parse_args().study)
