"""Read matched command-order experiments and the two-world information checks."""

import csv
import json
import math
from itertools import product
from statistics import fmean

from harness.storage import require
from motifs import ORDERS, SYSTEMS, SPLITS
from motifs.models import MODELS
from scripts import planar_contrasts as pc
from scripts.compare import holm, write_csv
from scripts.motifs_checks import PAIRS
from scripts.orbit_contrasts import statistics
from scripts.sweep_summary import OUT
from scripts.turn_contrasts import direction
from study.run import file_hash

SEEDS = tuple(range(57101, 57133))
TASKS = tuple(k + "_" + p for k, p in product(SYSTEMS, ORDERS))
METRICS = tuple(prefix + k for k in SPLITS[1:] for prefix in ("", "zero_")) + ("consistency",)
PANELS = PAIRS | {"dense": SYSTEMS[-2:]}
MAIN = ("probe", "margin", "swap", "chain")


def comparisons():
    for policy, base in (("three", "two"), ("four", "three"), ("four", "two")):
        for k in MODELS:
            yield policy, k, base, k
    for p in ORDERS:
        for a, b in (
            ("liquid", "swiglu"),
            ("liquid", "gru"),
            ("liquid", "affine"),
            ("liquid", "cfc"),
            ("liquid", "delta"),
            ("liquid", "standalone"),
            ("read_liquid", "read_gru"),
            ("read_liquid", "read_swiglu"),
            ("one", "skew"),
            ("full", "skew"),
            ("full", "one"),
            ("full", "fixed"),
            ("full", "midpoint"),
        ):
            yield p, a, p, b
        for k in ("liquid", "swiglu", "gru"):
            yield p, "read_" + k, p, k
            yield p, "full", p, "read_" + k
            yield p, "full", p, k


def read(parent, seeds, *, models=MODELS, metrics=METRICS, prefix="motifs_"):
    folder = OUT / parent
    source = pc.load(
        folder,
        seeds,
        models=models,
        tasks=TASKS,
        prefix=prefix,
        metrics=metrics,
        primary="probe",
    )
    panels, means = {}, []
    for design in ORDERS:
        groups = {p: tuple(k + "_" + design for k in names) for p, names in PANELS.items()}
        grid, summary = pc.panels(source, models, seeds, groups=groups, metrics=metrics)
        panels.update({(p, design, m, s): r for (p, m, s), r in grid.items()})
        means.extend(dict(policy=design) | r for r in summary)
    checks = OUT / (parent + "_checks")
    path = checks / "checks.csv"
    meta = json.loads((checks / "manifest.json").read_text())
    require(
        meta["study"] == json.loads((folder / "plan.json").read_text())["identity"]
        and meta["files"][path.name] == file_hash(path),
        "Missing matched pairs",
    )
    floors = {}
    with path.open() as f:
        for (s, p, d, m), r in zip(
            product(seeds, PAIRS, ORDERS, models), csv.DictReader(f), strict=True
        ):
            row = panels[p, d, m, s]
            floor = float(r["half_rms"])
            diff = float(r["difference_mse"])
            blind = d == "two" or (p == "damping" and d == "three")
            require(
                (str(s), p, d, m, str(blind))
                == (r["seed"], r["pair"], r["policy"], r["model"], r["blind"])
                and 0 < floor == floors.setdefault((s, p), floor)
                and math.isclose(row["probe"], float(r["rms"]), rel_tol=1e-10, abs_tol=1e-14)
                and math.isclose(row["probe"] ** 2, diff + float(r["center_mse"]), abs_tol=1e-13),
                "Probe score disagreement",
            )
            row.update(difference=math.sqrt(diff), floor=floor, excess=float(r["excess"]))
            if blind:
                require(
                    math.isclose(row["difference"], floor)
                    and r["same_weights"] == r["same_trace"] == r["same_predictions"] == "True"
                    and r["left"] == r["right"],
                    "Hidden pair mismatch",
                )
    for row in means:
        if row["panel"] in PAIRS:
            for k in ("difference", "floor", "excess"):
                row[k] = fmean(
                    panels[row["panel"], row["policy"], row["model"], s][k] for s in seeds
                )
    return panels, means


def compare(data, seeds, pairs, *, extra=()):
    tests, draws = [], []
    for p, (a, m, b, c) in product(PANELS, pairs):
        tags = dict(panel=p, policy=a, model=m, reference=b, control=c)
        metrics = MAIN + extra + (("difference",) if p in PAIRS else ())
        start = len(draws)
        for s in seeds:
            x, y = data[p, a, m, s], data[p, b, c, s]
            require(
                all(
                    x["zero_" + k] == y["zero_" + k]
                    for k in ("probe", "swap", "chain", *extra)
                    if k != "outer" or a == b
                ),
                "Unpaired eval",
            )
            qualified = all(r["first"] and r["id_ok"] for r in (x, y))
            scores = {k: y[k] - x[k] for k in metrics if k != "margin"}
            scores["margin"] = scores["probe"] - (y["id"] - x["id"])
            draws.append(tags | dict(seed=s, qualified=qualified, **scores))
        group = draws[start:]
        for k in metrics:
            result = statistics([r[k] for r in group], sum(r["qualified"] for r in group))
            if k != "margin":
                result.update(
                    candidate=fmean(data[p, a, m, s][k] for s in seeds),
                    baseline=fmean(data[p, b, c, s][k] for s in seeds),
                )
            tests.append(tags | dict(metric=k) | result)
    return tests, draws


def decisions(tests):
    primary = {}
    for row in tests:
        key = tuple(row[k] for k in ("panel", "policy", "model", "reference", "control"))
        if row["metric"] == "margin":
            sign = direction({"margin_" + k: v for k, v in row.items()}, "margin_")
            row["both"] = bool(sign and sign == primary[key])
        else:
            sign = direction(row)
            if row["metric"] == "probe":
                primary[key] = sign
        row["direction"] = sign


def compute(data, seeds=SEEDS):
    pairs = list(comparisons())
    require(len(set(pairs)) == len(pairs) == 111, "Wrong number of comparisons")
    tests, draws = compare(data, seeds, pairs)
    require(len(tests) == 1554, "Incomplete family")
    holm(tests)
    decisions(tests)
    return tests, draws


if __name__ == "__main__":
    for name, seeds in (("motifs_pilot", (56991,)), ("motifs_replication", SEEDS)):
        data, means = read(name, seeds)
        write_csv(OUT / name / "means.csv", means)
    tests, draws = compute(data)
    write_csv(OUT / name / "contrasts.csv", tests)
    write_csv(OUT / name / "contrast_seeds.csv", draws)
    for k in (*MAIN, "difference"):
        g = [r for r in tests if r["metric"] == k]
        print(
            k,
            len(g),
            sum(r["qualified"] == len(SEEDS) for r in g),
            [sum(r["direction"] == j for r in g) for j in (-1, 0, 1)],
            sum(bool(r.get("both")) for r in g),
        )
