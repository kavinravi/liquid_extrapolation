"""Test the effect of constraining the generator and rebuilding the lifted state."""

import csv
import json
import math
from itertools import product

from harness.storage import require
from scripts import planar_context_summary as pc
from scripts import planar_recovery_summary as pr
from scripts import unitary_study as study
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from scripts.unitary_replication import NAME, PRIOR
from study.run import file_hash

OUTCOMES = ("switch", "margin", "chain")
LEARNED = ("liquid", "gru", "context_liquid", "context_gru")
VERSIONS = tuple((m, h) for m in study.u.MODELS for h in study.heads(m))
MODELS = LEARNED + tuple(
    p + v
    for p in pr.PREFIX.values()
    for v in ("copy_refined", "wide", *(m + "_" + h for m, h in VERSIONS))
)


def pairs():
    for p in pr.PREFIX.values():
        for m in study.u.MODELS[1:-1]:
            yield p + m + "_linear", p + "free_linear"
        for a, b in (
            ("fluid2", "drift"),
            ("fluid4", "fluid2"),
            ("field4", "field2"),
            ("reference", "field2"),
            ("field2", "fluid2"),
            ("field4", "fluid4"),
        ):
            yield p + a + "_linear", p + b + "_linear"
            if a != "fluid2" and a != "field2":
                yield p + a + "_refresh", p + b + "_refresh"
        for m in study.u.MODELS:
            left = p + m + "_"
            yield left + "end", left + "linear"
            yield left + "refresh", left + "end"
            if m in study.u.NORMALIZE:
                yield left + "ratio", left + "linear"
                yield left + "end", left + "ratio"
        for h in ("linear", "refresh"):
            yield p + "reference_" + h, p + "copy_refined"
            yield p + "field4_" + h, p + "wide"
    for m in LEARNED:
        yield "clean_fluid4_linear", m


def read(path, identity, s, grid):
    meta = json.loads((path / "manifest.json").read_text())
    file = path / "scores.csv"
    require(
        meta["study"] == identity
        and meta["seed"] == s
        and meta["files"][file.name] == file_hash(file),
        "Mismatched generator archive",
    )
    with file.open() as f:
        roster = product(pc.TASKS, pr.NOISE, VERSIONS)
        for r, (task, n, (m, h)) in zip(csv.DictReader(f), roster, strict=True):
            t = "planar_" + task
            base = grid[task, "gru", s]
            d = {k: base[k] if k.startswith("zero_") else float(r[k]) for k in pc.METRICS}
            ok = d["id"] < 0.5 * d["zero_id"]
            require(
                (t, s, n, m, h, meta["keys"][t]["train"], str(ok))
                == (
                    r["task"],
                    int(r["seed"]),
                    float(r["noise"]),
                    r["model"],
                    r["head"],
                    r["train_key"],
                    r["id_ok"],
                )
                and all(0 <= v < math.inf for v in d.values())
                and (h == "refresh" or d["consistency"] < 1e-7),
                "Incorrect spectral forecast",
            )
            grid[task, pr.PREFIX[n] + m + "_" + h, s] = d | dict(first=True, id_ok=ok)


def load(parent, prior, name, seeds):
    grid = pc.load(OUT / parent, seeds)
    identity = json.loads((OUT / parent / "plan.json").read_text())["identity"]
    for s in seeds:
        leaf = str(s) if len(seeds) > 1 else ""
        pr.read(OUT / prior / leaf, identity, s, grid)
        read(OUT / name / leaf, identity, s, grid)
    return pc.panels(grid, MODELS, seeds)


def compute(data, seeds=pc.SEEDS):
    require(set(data) == set(product(pc.PANELS, MODELS, seeds)), "Missing paired result")
    roster = list(pairs())
    require(len(roster) == len(set(map(frozenset, roster))) == 88, "Wrong comparison count")
    tests, draws = pc.compare(data, seeds, ((a, b, a, b) for a, b in roster), OUTCOMES)
    require(len(tests) == 2904, "Mismatched test family")
    return tests, draws


if __name__ == "__main__":
    for args in (
        ("planar_pilot", "planar_recovery", "unitary_pilot", (54991,)),
        (pc.PARENT, PRIOR, NAME, pc.SEEDS),
    ):
        data, means = load(*args)
        write_csv(OUT / args[2] / "means.csv", means)
    tests, draws = compute(data)
    write_csv(OUT / NAME / "contrasts.csv", tests)
    write_csv(OUT / NAME / "contrast_seeds.csv", draws)
    for k in OUTCOMES:
        g = [r for r in tests if r["metric"] == k]
        print(
            k,
            len(g),
            sum(r["qualified"] == len(pc.SEEDS) for r in g),
            [sum(r["direction"] == i for r in g) for i in (-1, 0, 1)],
            sum(bool(r["both"]) for r in g),
        )
