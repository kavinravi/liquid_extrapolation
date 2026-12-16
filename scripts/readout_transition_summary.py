"""Compare map and field estimates from the same scalar readings."""

import csv
import json
import math
from itertools import product
from statistics import fmean

import numpy as np

import readouts as r
from harness.storage import require
from scripts.compare import write_csv
from scripts.readout_contrasts import SECTIONS, SPLITS, compare
from scripts.readout_replication import NAME, SEEDS
from scripts.readout_shared import PILOT, maps
from scripts.sweep_summary import OUT
from study.run import file_hash

ROOT = OUT / "readout_transitions"
METHODS = maps.METHODS + PILOT
METRICS = [k + suffix for k in SPLITS for suffix in ("", "_lift")] + ["train", "consistency"]


def contrasts():
    return [("shared", m) for m in METHODS if m != "shared"] + [
        ("field", m) for m in ("map", "first", "field4")
    ]


def read(seed):
    folder = ROOT / str(seed)
    prior = OUT / NAME / str(seed) / "manifest.json"
    source = json.loads(prior.read_text())
    meta = json.loads((folder / "manifest.json").read_text())
    p = folder / "scores.csv"
    require(
        source["seed"] == meta["seed"] == seed
        and source["study"] == meta["study"]
        and meta["sources"][str(prior.relative_to(maps.ROOT))] == file_hash(prior)
        and meta["files"][p.name] == file_hash(p),
        "Changed forecasts",
    )
    x = {k: r.generate(seed, k, 256) for k in ("id", "switch")}
    zero = {
        (task, k): np.sqrt(
            np.mean(r.simulate(v, r.system(seed, task))[1].astype("f").astype(float) ** 2)
        )
        for task in r.LAWS
        for k, v in x.items()
    }
    ordered = product(r.LAWS, METHODS)
    values = {}
    with p.open() as f:
        for row, (task, m) in zip(csv.DictReader(f), ordered, strict=True):
            ok = row["id_ok"] == "True"
            require(
                (int(row["seed"]), row["task"], row["method"], row["train_key"])
                == (seed, "readouts_" + task, m, source["keys"]["readouts_" + task]["train"])
                and row["id_ok"] in ("True", "False")
                and ok == (float(row["id"]) < 0.5 * zero[task, "id"]),
                "Changed test or ID",
            )
            d = {k: float(row[k]) for k in METRICS}
            require(all(0 <= v < math.inf for v in d.values()), "Invalid scores")
            values[task, m] = d | dict(
                id_ok=ok, zero_id=zero[task, "id"], zero_switch=zero[task, "switch"]
            )
    return values


def summarize(seeds=SEEDS):
    data = {}
    for seed in seeds:
        values = read(seed)
        for panel, laws in SECTIONS.items():
            for m in METHODS:
                group = [values[law, m] for law in laws]
                data[panel, m, seed] = dict(
                    first=True,
                    id_ok=all(d["id_ok"] for d in group),
                    **{
                        k: math.sqrt(fmean(d[k] ** 2 for d in group))
                        for k in (*METRICS, "zero_id", "zero_switch")
                    },
                )
    rows = []
    for panel, m in product(SECTIONS, METHODS):
        group = [data[panel, m, s] for s in seeds]
        rows.append(
            dict(
                panel=panel,
                method=m,
                n=len(group),
                qualified=sum(d["id_ok"] for d in group),
                **{k: fmean(d[k] for d in group) for k in (*METRICS, "zero_id", "zero_switch")},
            )
        )
    tests, draws = compare(data, seeds, SECTIONS, METHODS, contrasts())
    require(len(rows) == 91 and len(tests) == 105, "Incomplete study")
    return rows, tests, draws


if __name__ == "__main__":
    means, tests, draws = summarize()
    write_csv(ROOT / "means.csv", means)
    write_csv(ROOT / "contrasts.csv", tests)
    write_csv(ROOT / "contrast_seeds.csv", draws)
    print(
        len(draws),
        sum(r["qualified"] == 24 for r in tests),
        [sum(r["direction"] == v for r in tests) for v in (-1, 0, 1)],
        sum(r["both"] for r in tests),
    )
