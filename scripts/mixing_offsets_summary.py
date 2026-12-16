"""Repeat every paired decision while varying only the input subtraction."""

import csv
import json
from itertools import product

from harness.storage import require
from scripts import mixing_active_summary as a, mixing_grid_summary as g, mixing_jitter_summary as j
from scripts.mixing_offsets import STUDIES, NAME

STUDY = {
    a.study.NAME: (a.CONDITIONS, a.pairs, (72, 784)),
    g.grid.PILOT + "_replication": (g.grid.CONDITIONS, g.pairs, (102, 1122)),
    j.j.PILOT + "_replication": (j.j.CONDITIONS, j.pairs, (67, 737)),
}


def data(name, estimates, scores):
    changed = {}
    groups = {
        h: dict(study=name, head=h, altered=0, count=0, max_gap=0.0, mean_gap=0.0, shift=0.0)
        for h in a.study.HEADS
    }
    todo = set()
    for worker in range(4):
        path = a.OUT / NAME / f"worker_{worker}"
        meta = json.loads((path / "manifest.json").read_text())
        for row in a.tables(path, meta, "estimates"):
            if row["study"] == name:
                key = a.key(row), int(row["seed"])
                require(
                    key in estimates and key not in changed and row["changed"] in ("True", "False"),
                    "Wrong subtraction key",
                )
                changed[key] = row["changed"] == "True"
                if changed[key]:
                    todo.update((*key, t, h) for t, h in product(a.study.LENGTHS, a.study.HEADS))
        for row in a.tables(path, meta, "scores"):
            if row["study"] != name:
                continue
            key = a.key(row), int(row["seed"]), int(row["length"]), row["head"]
            todo.remove(key)
            before, after = float(row["prior"]), float(row["mse"])
            require(before == scores[key]["mse"] and 0 <= after <= 4, "Different parent score")
            scores[key]["mse"] = after
            group = groups[row["head"]]
            group["count"] += int(row["count"])
            group["shift"] = max(group["shift"], abs(before - after))
            for f in ("mean_gap", "max_gap"):
                group[f] = max(group[f], float(row[f]))
    require(not todo and changed.keys() == estimates.keys(), "Missing recalculation")
    return [r | dict(fits=len(estimates), altered=sum(changed.values())) for r in groups.values()]


def analyze():
    compared, details = [], []
    for name, (conditions, pairs, sizes) in STUDY.items():
        seeds = STUDIES[name]
        estimates, scores = a.read(name, seeds, conditions)
        details.extend(data(name, estimates, scores))
        tests, _ = a.compute(estimates, scores, seeds, pairs, sizes)
        with (a.OUT / name / "contrasts.csv").open() as f:
            for row, old in zip(tests, csv.DictReader(f), strict=True):
                require(
                    all(
                        str(row[k]) == old[k]
                        for k in (
                            "labels",
                            "cap",
                            "policy",
                            "control_labels",
                            "control_cap",
                            "control",
                            "metric",
                            "n",
                        )
                    ),
                    "Changed comparisons",
                )
                compared.append(
                    dict(
                        study=name,
                        **row,
                        prior_direction=old["direction"],
                        prior_benefit=old["benefit"],
                        prior_p_holm=old["p_holm"],
                        change=row["benefit"] - float(old["benefit"]),
                        flipped=int(row["direction"] != int(old["direction"])),
                    )
                )
    require(len(compared) == 2643 and len(details) == 9, "Incomplete sensitivity check")
    return compared, details


if __name__ == "__main__":
    compared, details = analyze()
    a.write_csv(a.OUT / NAME / "contrasts.csv", compared)
    a.write_csv(a.OUT / NAME / "sensitivity.csv", details)
    print(
        len(compared), sum(r["flipped"] for r in compared), max(abs(r["change"]) for r in compared)
    )
