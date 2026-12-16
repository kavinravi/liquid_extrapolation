"""Separate optimizer variability and variation across the six held-out BROAD records."""

import csv
import json
import math
from itertools import product
from statistics import fmean, stdev

from attitude import SCHEMES, TRIALS
from harness.storage import require
from scripts.compare import write_csv
from scripts.sweep_summary import OUT, index
from study.run import file_hash

NAME = "broad_evaluation"
SEEDS = tuple(range(48001, 48025))
RECORDS = {k: v for k, v in TRIALS["attitude_eval"].items() if k != "train"}
COUNTS = {
    "id": (108, 112, 128, 131, 111, 115),
    "short": (464, 453, 536, 525, 479, 467),
    "longer": (19, 27, 28, 32, 19, 27),
}


def contrasts():
    for m in (
        "stay",
        "unit_reverse",
        "unit_mean",
        "unit_fixed",
        "unit_full",
        "ls",
        "ls_zero",
        "ls_fixed",
        "ls_learned",
        "blind",
        "linear",
        "rigid",
        "fixed",
        "learned",
        "phase",
        "rate",
        "both",
    ):
        yield m, "unit"
    for m in (
        "blind",
        "linear",
        "fixed",
        "learned",
        "phase",
        "rate",
        "both",
        "ls",
        "ls_fixed",
        "ls_learned",
    ):
        yield m, "rigid"
    for m in ("ls_reverse", "ls_mean", "ls_full", "ls_zero", "ls_fixed", "ls_learned"):
        yield m, "ls"
    for m, others in (
        ("liquid", ("gru", "swiglu")),
        ("cfc", ("gru",)),
        ("axis", ("axis_static", "liquid", "swiglu", "gru")),
    ):
        for c in others:
            yield m, c


def dropped(record_mse, counts):
    """RMSE after dropping each trial, with all remaining windows equally weighted."""
    return [
        math.sqrt(
            math.fsum(
                x * n for i, (x, n) in enumerate(zip(record_mse, counts, strict=True)) if i != k
            )
            / (sum(counts) - counts[k])
        )
        for k in range(len(counts))
    ]


def read():
    folder = OUT / (NAME + "_scores")
    meta = json.loads((folder / "manifest.json").read_text())
    study = index(OUT / NAME / "report")
    require(
        study["id"] == meta["study"]
        and study["planned"] == study["replayed"] == study["complete"] == 480
        and study["max_abs"] == 0
        and meta["replay"] == file_hash(OUT / NAME / "replay.json"),
        "Unverified fit",
    )

    def table(key):
        path = folder / key
        require(meta["files"][key] == file_hash(path), "Changed scores")
        with path.open() as f:
            return list(csv.DictReader(f))

    scores = {}
    for r in table("scores.csv"):
        m, s, g, k, j = r["model"], int(r["seed"]), r["group"], r["scheme"], int(r["record"])
        nums = COUNTS.get(k, COUNTS["id"])
        n = nums[j - 4] if j else sum(nums[i - 4] for i in RECORDS[g])
        key = m, s, g, k, j
        require(
            key not in scores and n == int(r["windows"]) and math.isfinite(float(r["rmse"])),
            "Window count or repeated score",
        )
        scores[key] = r
    flags = {(r["model"], int(r["seed"])): r["id_ok"] == "True" for r in table("models.csv")}
    models = sorted({m for m, *_ in scores})
    arms = {m: SEEDS if (m, SEEDS[0]) in flags else (0,) for m in models}
    expected = {
        (m, s, g, k, j)
        for m, a in arms.items()
        for g, records in RECORDS.items()
        for s, k, j in product(a, SCHEMES, (*records, 0))
    }
    require(
        scores.keys() == expected
        and len(arms) == 33
        and len(flags) == 480
        and sum(flags.values()) == study["id_pass"],
        "Missing panel",
    )
    return scores, arms, flags


def analyze(scores, arms, flags):
    summaries, tests, shifts = [], [], []

    def get(m, s, g, k, j=0, col="rmse"):
        return float(scores[m, s if arms[m] != (0,) else 0, g, k, j][col])

    for m, seeds in arms.items():
        p0 = [get(m, s, "slow", "id") for s in seeds]
        passing = [
            x < 0.5 * get(m, s, "slow", "id", 0, "zero") for x, s in zip(p0, seeds, strict=True)
        ]
        if seeds != (0,):
            require(passing == [flags[m, s] for s in seeds], "Different ID criterion")
        beats = sum(x < get("stay", 0, "slow", "id") for x in p0)
        for g, records in RECORDS.items():
            for k, j in product(SCHEMES, (*records, 0)):
                sample = scores[m, seeds[0], g, k, j]
                values = [get(m, s, g, k, j) for s in seeds]
                if not j:
                    for s, v in zip(seeds, values, strict=True):
                        y = sum(
                            get(m, s, g, k, n) ** 2 * get(m, s, g, k, n, "windows") for n in records
                        )
                        require(
                            math.isclose(v**2, y / float(sample["windows"]), rel_tol=1e-12),
                            "Different pooling",
                        )
                summaries.append(
                    dict(
                        model=m,
                        group=g,
                        scheme=k,
                        record=j,
                        windows=sample["windows"],
                        fits=len(seeds),
                        id_pass=sum(passing),
                        beats_stay=beats,
                        rmse=fmean(values),
                        sd=stdev(values) if len(values) > 1 else "",
                        low=min(values),
                        high=max(values),
                        **{
                            col: fmean(get(m, s, g, k, j, col) for s in seeds)
                            if sample[col]
                            else ""
                            for col in ("consistency", "vector")
                        },
                    )
                )
            for k, c in (
                ("short", "id"),
                ("longer", "id"),
                ("coarse", "id"),
                ("repeat", "id"),
                ("fine", "repeat"),
            ):
                shifts.append(compare(scores, arms, m, m, g, k, c))
    pairs = tuple(contrasts())
    require(len(pairs) == len(set(map(frozenset, pairs))) == 40, "Wrong reference count")
    for (m, c), g, k in product(pairs, RECORDS, SCHEMES):
        tests.append(compare(scores, arms, m, c, g, k, k))
    return summaries, tests, shifts


def compare(scores, arms, m, c, group, k, control_scheme):
    records = RECORDS[group]
    seeds = SEEDS if arms[m] != (0,) or arms[c] != (0,) else (0,)

    def values(method, scheme, s):
        i = s if arms[method] != (0,) else 0

        def value(j):
            return scores[method, i, group, scheme, j]

        rows = [value(j) for j in records]
        a = [float(r["rmse"]) for r in rows]
        n = [int(r["windows"]) for r in rows]
        return [float(value(0)["rmse"]), *a, *dropped([x * x for x in a], n)]

    diffs = []
    for s in seeds:
        x = values(m, k, s)
        y = values(c, control_scheme, s)
        diffs.append([b - a for a, b in zip(x, y, strict=True)])
    pooled, *byrecord = map(fmean, zip(*diffs, strict=True))
    per, omit = byrecord[: len(records)], byrecord[len(records) :]
    return dict(
        model=m,
        control=c,
        group=group,
        scheme=k,
        control_scheme=control_scheme,
        n=len(seeds),
        benefit=pooled,
        sd=stdev(d[0] for d in diffs) if len(seeds) > 1 else "",
        favorable=sum(v > 0 for v in per),
        records=len(per),
        minimum=min(per),
        maximum=max(per),
        drop_min=min(omit),
        drop_max=max(omit),
        **{f"trial_{j}": v for j, v in zip(records, per, strict=True)},
        **{f"without_{j}": v for j, v in zip(records, omit, strict=True)},
    )


if __name__ == "__main__":
    tables = analyze(*read())
    for key, table in zip(("summaries", "comparisons", "shifts"), tables, strict=True):
        write_csv(OUT / NAME / (key + ".csv"), table)
        print(key, len(table))
