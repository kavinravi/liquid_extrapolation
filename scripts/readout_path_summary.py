"""Roll up the matched cells, speed mixtures, convergence and decoder experiments."""

import csv
import json
import math
from collections import defaultdict
from itertools import product
from statistics import fmean

import readouts as r
from harness.storage import require
from scripts import readout_resolution as resolution, readout_decoding as decoding
from scripts.compare import write_csv
from scripts.readout_deploy import CELLS, SEEDS, SPLITS, TITLE
from scripts.readout_replication import PARENT
from scripts.sweep_summary import OUT
from study.run import file_hash

MIXTURES = ("zero", "plus", "minus", "pair", "redraw", "prior_8", "prior_24")


def read(folder, name):
    meta = json.loads((folder / "manifest.json").read_text())
    p = folder / (name + ".csv")
    require(file_hash(p) == meta["files"][p.name], "Changed results")
    with p.open() as f:
        return list(csv.DictReader(f))


def inventory(rows, keys, levels):
    data = {tuple(r[k] for k in keys): r for r in rows}
    require(
        len(data) == len(rows) and set(data) == set(product(*levels)), "Missing or repeated row"
    )
    return data


def aggregate(data, keys, metrics):
    groups = defaultdict(list)
    for r0 in data:
        groups[tuple(r0[k] for k in keys)].append(r0)
    for k, g in groups.items():
        require(len(g) == len(SEEDS), "Incomplete draw set")
        yield (
            dict(zip(keys, k, strict=True))
            | dict(n=len(g))
            | {
                m: (max if m.endswith(("peak", "agreement")) else fmean)(float(r0[m]) for r0 in g)
                for m in metrics
            }
        )


def deployment():
    root = OUT / TITLE
    cases, risks = [], []
    for seed in SEEDS:
        for dst, label in ((cases, "scores"), (risks, "risks")):
            table = read(root / str(seed), label)
            require(all(int(x["seed"]) == seed for x in table), "Seed mismatch")
            dst.extend(table)
    seeds = tuple(map(str, SEEDS))
    tasks = ["readouts_" + k for k in r.LAWS]
    inventory(cases, ("seed", "task", "method"), (seeds, tasks, CELLS))
    data = inventory(risks, ("seed", "split", "method"), (seeds, SPLITS, (*CELLS, *MIXTURES)))
    for (seed, k, m), v in data.items():
        require(
            v["floor"] == data[seed, k, "double"]["floor"]
            and math.isclose(
                float(v["mse"]),
                float(v["floor"]) + float(v["excess"]),
                abs_tol=2e-28,
                rel_tol=5.0e-13,
            ),
            "Inconsistent floor",
        )
    with (OUT / PARENT / "report/trials.csv").open() as f:
        original = inventory(
            [z for z in csv.DictReader(f) if z["model"] == "shear2"],
            ("seed", "task"),
            (seeds, tasks),
        )
    groups = defaultdict(list)
    for v in cases:
        if "blind" in v["task"]:
            continue
        old = original[v["seed"], v["task"]]
        groups[v["method"], old["id_ok"]].append((v, old))
    means = []
    for (m, ok), g in groups.items():
        means.append(
            dict(
                method=m,
                original_id=ok,
                n=len(g),
                passes=sum(x["id_ok"] == "True" for x, _ in g),
                original_switch=fmean(float(x["primary"]) for _, x in g),
                **{k: fmean(float(v[k]) for v, _ in g) for k in (*SPLITS, "consistency")},
            )
        )
    write_csv(root / "cells.csv", means)
    write_csv(
        root / "means.csv",
        list(aggregate(risks, ("split", "method"), ("mse", "floor", "excess", "consistency"))),
    )


def numerical(folder, orders, metrics):
    root = OUT / folder
    rows = read(root, "scores")
    keys = ("split", "order")
    inventory(rows, ("seed", *keys), (tuple(map(str, SEEDS)), SPLITS, tuple(map(str, orders))))
    summary = list(aggregate(rows, keys, metrics))
    write_csv(root / "means.csv", summary)


if __name__ == "__main__":
    deployment()
    numerical("readout_resolution", resolution.ORDERS, ("peak", "error", "mse", "floor", "excess"))
    numerical(
        decoding.NAME,
        decoding.ORDERS,
        (
            "bank_s",
            "fixed_s",
            "lifted_s",
            "agreement",
            *[
                f"{m}_{k}"
                for m, k in product(("fixed", "lifted", "wrapped"), ("peak", "mse", "risk"))
            ],
        ),
    )
