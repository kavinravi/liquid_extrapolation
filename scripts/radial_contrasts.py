"""Paired comparisons at the short interval on two matched case banks."""

import csv
import json
from statistics import fmean

from radial import RULES
from scripts.compare import effect, holm, write_csv
from scripts.fractional_contrasts import SPLITS, decode
from scripts.sweep_summary import OUT, index
from study.run import file_hash


def comparisons():
    for control in ("blend", "staged", "quadratic", "regular"):
        yield ("free", control), ("free", "implicit")
    yield ("free", "regular"), ("free", "polygon")
    yield ("linear", "regular"), ("free", "regular")
    yield ("slow", "regular"), ("fast", "regular")
    yield ("liquid", "quadratic"), ("free", "implicit")


def analyze(data, tasks, seeds):
    pairs, tests = [], []
    if len(set(seeds)) != 12 or len(seeds) != 12:
        raise ValueError("Need 12 fitting seeds")
    for name in tasks:
        for base, model in comparisons():
            info = dict(task=name, model="/".join(model), baseline="/".join(base))
            group = []
            for seed in seeds:
                row = dict(**info, seed=seed, valid=True, qualified=True)
                for split in SPLITS:
                    (a, qa, ma), (b, qb, mb) = (
                        data[name, seed, *item, split] for item in (base, model)
                    )
                    row["qualified"] &= qa and qb
                    row["valid"] &= ma and mb and a is not None and b is not None
                    row[split] = a - b if a is not None and b is not None else None
                    if split == "short":
                        row.update(control=a, candidate=b)
                group.append(row)
            pairs.extend(group)
            row = dict(
                **info,
                valid=sum(r["valid"] for r in group),
                qualified=sum(r["qualified"] for r in group),
                p=1.0,
            )
            if row["valid"] == 12:
                row.update(effect([r["short"] for r in group]))
                for field in ("control", "candidate", "mixed", "long", "extended"):
                    row[field] = fmean(r[field] for r in group)
            if row["qualified"] < 12:
                row["p"] = 1.0
            tests.append(row)
    holm(tests)
    for r in tests:
        r["passes"] = bool(
            r["valid"] == r["qualified"] == 12
            and r["low"] > 0
            and r["p_holm"] < 0.05
            and min(r["mixed"], r["long"]) >= 0
            and r["candidate"] <= 0.9 * r["control"]
        )
    return tests, pairs


def run():
    scores = OUT / "radial_scores"
    meta = json.loads((scores / "manifest.json").read_text())
    values = {}
    for key, name, count in (
        ("study", "radial", 288),
        ("reference", "fractional_replication", 336),
    ):
        folder = OUT / (name + "_scores")
        manifest = json.loads((folder / "manifest.json").read_text())
        view = index(OUT / name / "report")
        if (
            view["attempts"] != count
            or view["replayed"] != count
            or view["id"] != meta[key]
            or view["id"] != manifest["study"]
            or file_hash(folder / "scores.csv") != manifest["files"]["scores.csv"]
        ):
            raise ValueError("Changed parent, scores or trial inventory")
        with (folder / "scores.csv").open() as f:
            table = list(csv.DictReader(f))
        entries = decode(table)
        if values.keys() & entries.keys():
            raise ValueError("Ambiguous score")
        if key == "study":
            if len(entries) != 288 * len(RULES) * len(SPLITS):
                raise ValueError("Missing radial results")
            for r in table:
                if r["split"] == "double":
                    k = r["task"], int(r["seed"]), r["model"], r["rule"], "double"
                    a, qualified, _ = entries[k]
                    entries[k] = (
                        a,
                        qualified,
                        bool(r["double_diff"]) and 0 <= float(r["double_diff"]) < 1e-4,
                    )
        values.update(entries)
    cfg = json.loads((OUT / "radial/report/study.json").read_text())["config"]
    tests, pairs = analyze(values, cfg["tasks"], cfg["seeds"])
    if len(tests) != 32 or len(pairs) != 384:
        raise ValueError("Wrong comparison inventory")
    write_csv(scores / "contrasts.csv", tests)
    write_csv(scores / "pairs.csv", pairs)
    print(sum(r["passes"] for r in tests), "of 32 comparisons passed")


if __name__ == "__main__":
    run()
