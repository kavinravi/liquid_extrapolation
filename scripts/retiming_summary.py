"""Compare training partitions and models on exactly matched measurement banks."""

import csv
import json
from itertools import combinations, product
from statistics import fmean

from harness.storage import require
from retiming import DIRECTIONS, FAMILIES, PAIRS, SPLITS
from scripts import planar_contrasts as pc
from scripts.compare import holm, write_csv
from scripts.orbit_contrasts import statistics
from scripts.sweep_summary import OUT
from scripts.turn_contrasts import direction
from study.run import file_hash


SEEDS = tuple(range(56101, 56125))
LARGE = ("swiglu", "gru", "liquid", "shear")
MODELS = (*LARGE, "field", "refined", "drift", *pc.HYBRIDS, "clock", "kick", "shifted")
METRICS = pc.METRICS + ("seven", "zero_seven", "eight", "zero_eight")
SYSTEMS = tuple(f + "_" + d for f, d in product(FAMILIES, DIRECTIONS))
TASKS = tuple(t + "_" + p for t, p in product(SYSTEMS, PAIRS))
PANELS = (
    {f: tuple(f + "_" + d for d in DIRECTIONS) for f in FAMILIES}
    | {d: tuple(f + "_" + d for f in FAMILIES) for d in DIRECTIONS}
    | {"all": SYSTEMS}
)
MAIN = ("seven", "margin", "eight", "switch", "long")


def comparisons():
    for (b, a), m in product(combinations(PAIRS, 2), MODELS):
        yield a, m, b, m
    for a in PAIRS:
        for m, c in (
            ("liquid", "swiglu"),
            ("liquid", "gru"),
            ("shear", "liquid"),
            ("shear", "gru"),
            ("clock", "field"),
            ("refined", "field"),
            ("kick", "drift"),
            ("kick", "shifted"),
        ):
            yield a, m, a, c
        for m in LARGE:
            name = "context_" + m
            if m != "liquid":
                yield a, "context_liquid", a, name
            for c in (m, "field", "clock"):
                yield a, name, a, c


def read(name, seeds):
    folder = OUT / name
    source = pc.load(
        folder,
        seeds,
        models=MODELS,
        tasks=TASKS,
        prefix="retiming_",
        metrics=METRICS,
        primary="seven",
    )
    checks = OUT / (name + "_checks")
    metadata = json.loads((checks / "manifest.json").read_text())
    p = checks / "checks.csv"
    require(
        file_hash(p) == metadata["files"][p.name]
        and json.loads((folder / "plan.json").read_text())["identity"] == metadata["study"],
        "Missing symmetry check",
    )
    with p.open() as f:
        for r, (s, t) in zip(csv.DictReader(f), product(seeds, TASKS), strict=True):
            a, b = (source[t, m, s] for m in ("kick", "shifted"))
            require(
                (int(r["seed"]), r["task"]) == (s, "retiming_" + t)
                and (a["seven"], b["seven"]) == (float(r["kick"]), float(r["shifted"])),
                "Missing pair",
            )
            if not t.endswith("_adjacent"):
                require(
                    all(r[k] == "True" for k in ("same_weights", "same_trace", "same_even"))
                    and all(a[k] == b[k] for k in METRICS if k != "seven"),
                    "Parity disagreement",
                )
    for t, m, s in product(SYSTEMS, MODELS, seeds):
        group = [source[t + "_" + p, m, s] for p in PAIRS]
        require(
            all(len({r["zero_" + k] for r in group}) == 1 for k in SPLITS[1:])
            and all(r["zero_id"] == r["zero_seven"] == r["zero_eight"] for r in group),
            "Unpaired observations",
        )
    data, means = {}, []
    for p in PAIRS:
        groups = {k: tuple(t + "_" + p for t in v) for k, v in PANELS.items()}
        g, rows = pc.panels(source, MODELS, seeds, groups=groups, metrics=METRICS)
        data.update({(panel, p, m, s): r for (panel, m, s), r in g.items()})
        means.extend(dict(policy=p) | row for row in rows)
    return data, means


def compute(data, seeds=SEEDS):
    roster = tuple(comparisons())
    require(
        len(roster) == len(set(roster)) == 176
        and set(data) == set(product(PANELS, PAIRS, MODELS, seeds)),
        "Incomplete training contrasts",
    )
    tests, draws = [], []
    for panel, (a, m, b, c) in product(PANELS, roster):
        tag = dict(panel=panel, policy=a, model=m, reference=b, control=c)
        start = len(draws)
        change = a == "adjacent" and b == "even"
        for s in seeds:
            u, v = data[panel, a, m, s], data[panel, b, c, s]
            delta = {k: v[k] - u[k] for k in MAIN if k != "margin"}
            delta["margin"] = delta["seven"] - (v["id"] - u["id"])
            if change:
                delta["interaction"] = delta["eight"] - delta["seven"]
            q = all(r["id_ok"] and r["first"] for r in (u, v))
            draws.append(tag | dict(seed=s, qualified=q, **delta))
        group = draws[start:]
        for k in (*MAIN, *(("interaction",) if change else ())):

            def average(policy, model):
                return fmean(data[panel, policy, model, s][k] for s in seeds)

            values = (
                {}
                if k in ("margin", "interaction")
                else dict(candidate=average(a, m), baseline=average(b, c))
            )
            scores = statistics([r[k] for r in group], sum(r["qualified"] for r in group))
            tests.append(tag | dict(metric=k) | values | scores)
    require(len(tests) == 5364, "Unexpected family size")
    holm(tests)
    primary = {}
    for r in tests:
        key = tuple(r[k] for k in ("panel", "policy", "model", "reference", "control"))
        if r["metric"] in ("margin", "interaction"):
            r["direction"] = direction({"abs_" + k: v for k, v in r.items()}, "abs_")
            if r["metric"] == "interaction" and abs(r["benefit"]) < 0.01:
                r["direction"] = 0
            if r["metric"] == "margin":
                r["both"] = bool(r["direction"] and r["direction"] == primary[key])
        else:
            r["direction"] = direction(r)
            if r["metric"] == "seven":
                primary[key] = r["direction"]
    return tests, draws


if __name__ == "__main__":
    for name, seeds in (("retiming_pilot", (55991,)), ("retiming_replication", SEEDS)):
        data, means = read(name, seeds)
        write_csv(OUT / name / "means.csv", means)
    tests, draws = compute(data)
    write_csv(OUT / name / "contrasts.csv", tests)
    write_csv(OUT / name / "contrast_seeds.csv", draws)
    for k in (*MAIN, "interaction"):
        g = [r for r in tests if r["metric"] == k]
        print(
            k,
            len(g),
            sum(r["qualified"] == len(SEEDS) for r in g),
            [sum(r["direction"] == i for r in g) for i in (-1, 0, 1)],
            sum(bool(r.get("both")) for r in g),
        )
