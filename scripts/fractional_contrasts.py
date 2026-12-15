"""Compute the three paired comparison families specified before replication."""

import csv
import json
import math
from collections import defaultdict
from statistics import fmean

from fractional import RULES
from scripts.compare import effect, holm, write_csv
from scripts.sweep_summary import OUT, index
from src.pilot import ROOT
from study.run import file_hash

SPLITS = ("id", "short", "extended", "double", "mixed", "long")
TWO_STEPS = {"blend", "remainder", "quadratic", "cubic", "halves"}


def comparisons():
    for model in ("gru", "liquid"):
        for rule in ("blend", "remainder"):
            yield "matched", (model, rule), (model, "quadratic")
        yield "more", (model, "power"), (model, "quadratic")
        yield "more", (model, "quadratic"), (model, "cubic")
    yield "cell", ("gru", "quadratic"), ("liquid", "quadratic")


def decode(rows):
    values = {}
    for r in rows:
        key = r["task"], int(r["seed"]), r["model"], r["rule"], r["split"]
        if key in values:
            raise ValueError("Duplicate score")
        if r["rule"] != "halves" and float(r["id_change"]) != 0:
            raise ValueError("Changed training grid")
        v = float(r["rmse"]) if r["rmse"] else None
        if (v is not None) != (r["finite"] == "True") or (
            v is not None and (v < 0 or not math.isfinite(v))
        ):
            raise ValueError("Invalid error")
        matches = True
        if r["split"] == "double" and r["rule"] in TWO_STEPS:
            matches = bool(r["double_diff"]) and 0 <= float(r["double_diff"]) < 1e-4
        values[key] = v, r["qualified"] == "True", matches
    return values


def contrasts(values, tasks, seeds, interrupted):
    if len(seeds) != 12 or len(set(seeds)) != 12:
        raise ValueError("Need 12 distinct seeds")
    families = defaultdict(list)
    pairs = []
    for task in tasks:
        for family, control, candidate in comparisons():
            spec = dict(
                family=family, task=task, baseline="/".join(control), model="/".join(candidate)
            )
            block = []
            for seed in seeds:
                row = dict(
                    **spec,
                    seed=seed,
                    qualified=True,
                    finite=True,
                    endpoint=True,
                    restarted=any(
                        "/".join([task, str(seed), arm]) in interrupted
                        for arm, _ in (control, candidate)
                    ),
                )
                for split in SPLITS:
                    (a, qa, ma), (b, qb, mb) = (
                        values.get((task, seed, m, r, split), (None, False, False))
                        for m, r in (control, candidate)
                    )
                    row["qualified"] &= qa and qb
                    row["finite"] &= a is not None and b is not None
                    row["endpoint"] &= ma and mb
                    row[split] = a - b if a is not None and b is not None else None
                    if split == "extended":
                        row.update(control=a, candidate=b)
                block.append(row)
            pairs.extend(block)
            test = dict(
                **spec,
                p=1.0,
                **{
                    k: sum(r[k] for r in block)
                    for k in ("qualified", "finite", "endpoint", "restarted")
                },
            )
            if test["finite"] == 12:
                test.update(effect([r["extended"] for r in block]))
                for k in ("control", "candidate", "mixed", "long"):
                    test[k] = fmean(r[k] for r in block)
            families[family].append(test)
    results = []
    for family in families.values():
        holm(family)
        for r in family:
            r["passes"] = bool(
                r["finite"] == r["qualified"] == r["endpoint"] == 12
                and not r["restarted"]
                and r["benefit"] >= 0.10 * r["control"]
                and r["low"] > 0
                and r["p_holm"] < 0.05
                and min(r["mixed"], r["long"]) >= 0
            )
            results.append(r)
    return results, pairs


def run():
    report = OUT / "fractional_replication/report"
    out = OUT / "fractional_replication_scores"
    meta = json.loads((out / "manifest.json").read_text())
    study = index(report)
    if (
        meta["study"] != study["id"]
        or study["complete"] != study["replayed"]
        or study["complete"] != 336
    ):
        raise ValueError("Incomplete replication or wrong identity")
    for name, sha in meta["sources"].items():
        if file_hash(ROOT / name) != sha:
            raise ValueError(f"Changed source {name}")
    if file_hash(out / "scores.csv") != meta["files"]["scores.csv"]:
        raise ValueError("Changed score table")
    cfg = json.loads((report / "study.json").read_text())["config"]
    with (out / "scores.csv").open() as f:
        values = decode(csv.DictReader(f))
    keys = {
        (task, s, m, r, k)
        for task in cfg["tasks"]
        for s in cfg["seeds"]
        for m in cfg["models"]
        for r in (("native",) if m in ("damped", "swiglu") else ("native", *RULES))
        for k in SPLITS
    }
    if not values.keys() <= keys:
        raise ValueError("Unknown scores")
    tests, pairs = contrasts(
        values, cfg["tasks"], cfg["seeds"], {a["key"] for a in meta["interrupted"]}
    )
    assert len(tests) == 36 and len(pairs) == 432
    write_csv(out / "contrasts.csv", tests)
    write_csv(out / "pairs.csv", pairs)
    print(
        len(values),
        "of",
        len(keys),
        "scores,",
        sum(x["passes"] for x in tests),
        "of",
        len(tests),
        "comparisons passed",
    )


if __name__ == "__main__":
    run()
