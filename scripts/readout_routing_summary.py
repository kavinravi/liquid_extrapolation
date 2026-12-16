"""Test hidden-state routing on two independent paired studies."""

import csv
import json
import math
from itertools import product
from statistics import fmean

from harness.storage import require
from readouts import LAWS
from scripts import planar_contrasts as pc, readout_contrasts as rc
from scripts.compare import holm, write_csv
from scripts.orbit_contrasts import statistics
from scripts.readout_routing import METHODS, SETS
from scripts.sweep_summary import OUT
from scripts.turn_contrasts import direction
from study.run import file_hash

GROUPS = {"readout": rc.SECTIONS, "planar": pc.PANELS}


def study(name, pilot=False):
    _, s, seeds, models = SETS[name]
    parent = name + ("_pilot" if pilot else "_replication")
    if pilot:
        seeds = (s,)
    settings = (
        dict(tasks=LAWS, prefix="readouts_", models=rc.LARGE + rc.PHYSICAL)
        if name == "readout"
        else dict(tasks=pc.TASKS)
    )
    source = pc.load(OUT / parent, seeds, **settings)
    identity = json.loads((OUT / parent / "plan.json").read_text())["identity"]
    folder = OUT / (parent + "_routing")
    inputs = {}
    for seed in seeds:
        path = folder / str(seed)
        meta = json.loads((path / "manifest.json").read_text())
        scores = path / "scores.csv"
        require(
            (meta["study"], meta["seed"], meta["files"][scores.name])
            == (identity, seed, file_hash(scores)),
            "Changed study",
        )
        with scores.open() as f:
            for r, (t, m, k) in zip(
                csv.DictReader(f), product(settings["tasks"], models, METHODS), strict=True
            ):
                base = source[t, m, seed]
                task = ("readouts_" if name == "readout" else "planar_") + t
                require(
                    (r["task"], r["model"], int(r["seed"]), r["method"], r["id_ok"])
                    == (task, m, seed, k, str(base["id_ok"])),
                    "Wrong model",
                )
                d = {x: base[x] if x.startswith("zero_") else float(r[x]) for x in pc.METRICS}
                require(
                    all(0 <= v < math.inf for v in d.values())
                    and all(d[x] == base[x] for x in ("id", "long", "short")),
                    "Held observations changed",
                )
                d.update(first=base["first"], id_ok=base["id_ok"])
                require(k != "base" or d == base, "Different baseline")
                inputs[t, (m, k), seed] = d
    data, means = pc.panels(inputs, tuple(product(models, METHODS)), seeds, groups=GROUPS[name])
    for r in means:
        r["model"], r["method"] = r["model"]
    return data, means


def compute(grids):
    rows, draws = [], []
    roster = tuple((k, "base") for k in METHODS[1:]) + tuple((k, "zero") for k in METHODS)
    for name, (_, _, seeds, models) in SETS.items():
        data = grids[name]
        require(
            set(data) == set(product(GROUPS[name], product(models, METHODS), seeds)),
            "Incomplete paired routing grid",
        )
        for p, m, (k, c) in product(GROUPS[name], models, roster):
            tag = dict(study=name, panel=p, model=m, method=k, control=c)
            start = len(draws)
            for s in seeds:
                r = data[p, (m, k), s]
                base = data[p, (m, "base"), s]
                a = r["switch"]
                b = base["switch" if c == "base" else "zero_switch"]
                q = all(t["id_ok"] and t["first"] for t in (r, base))
                draws.append(
                    tag | dict(seed=s, candidate=a, baseline=b, qualified=q, benefit=b - a)
                )
            g = draws[start:]
            means = {x: fmean(r[x] for r in g) for x in ("candidate", "baseline")}
            rows.append(
                tag | means | statistics([r["benefit"] for r in g], sum(r["qualified"] for r in g))
            )
    require(len(rows) == 2415, "Wrong family")
    holm(rows)
    for r in rows:
        r["direction"] = direction(r)
    return rows, draws


if __name__ == "__main__":
    grids = {}
    for name, pilot in product(SETS, (True, False)):
        data, means = study(name, pilot)
        if not pilot:
            grids[name] = data
        path = OUT / (name + ("_pilot" if pilot else "_replication") + "_routing")
        write_csv(path / "means.csv", means)
    rows, draws = compute(grids)
    write_csv(OUT / "routing_contrasts.csv", rows)
    write_csv(OUT / "routing_seeds.csv", draws)
    for name, c in product(SETS, ("base", "zero")):
        g = [r for r in rows if r["study"] == name and r["control"] == c]
        print(
            name,
            c,
            len(g),
            sum(r["qualified"] == r["n"] for r in g),
            [sum(r["direction"] == i for r in g) for i in (-1, 0, 1)],
        )
