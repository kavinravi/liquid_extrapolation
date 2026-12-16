"""Test switch transfer and the interaction with the initial drift prior."""

import json
import math
from itertools import product
from statistics import fmean

from harness.storage import require
from planar import DIRECTIONS, FAMILIES
from planar.models import CONTEXTS, RULES
from readouts import SPLITS
from scripts.compare import holm, write_csv
from scripts.exposure_contrasts import rows
from scripts.orbit_contrasts import statistics
from scripts.readout_contrasts import compare
from scripts.sweep_summary import OUT, index
from scripts.turn_contrasts import direction

PARENT = "planar_replication"
SEEDS = tuple(range(55101, 55133))
LARGE = ("swiglu", "gru", "liquid", "cfc", "delta", "spiral", "shear", "standalone")
HYBRIDS = tuple("context_" + m for m in CONTEXTS)
MODELS = LARGE + RULES + HYBRIDS
TASKS = tuple(f"{f}_{d}" for f, d in product(FAMILIES, DIRECTIONS))
PANELS = (
    {t: (t,) for t in TASKS}
    | {d: tuple(f"{f}_{d}" for f in FAMILIES) for d in DIRECTIONS}
    | {"all": TASKS}
)
METRICS = tuple(p + k for k in SPLITS[1:] for p in ("", "zero_")) + ("consistency",)


def pairs():
    yield "liquid", "swiglu"
    yield "liquid", "gru"
    yield "cfc", "gru"
    for m in LARGE:
        if m != "shear":
            yield "shear", m
    for m in (*RULES[1:], *CONTEXTS):
        yield "field", m
    for m in HYBRIDS:
        yield m, "field"
        yield m, m.removeprefix("context_")
        if m != "context_liquid":
            yield "context_liquid", m
    yield "context_shear", "context_swiglu"
    yield "context_shear", "context_gru"


def load(
    folder,
    seeds,
    *,
    models=MODELS,
    tasks=TASKS,
    prefix="planar_",
    metrics=METRICS,
    primary="switch",
    diagnostics=None,
):
    report = folder / "report"
    info = index(report)
    diagnostics = {} if diagnostics is None else diagnostics
    require(
        info["complete"] == info["planned"] - len(diagnostics) == info["replayed"]
        and info["max_abs"] == 0,
        "Replay mismatch",
    )
    cfg = json.loads((report / "study.json").read_text())["config"]
    require(
        tuple(cfg["seeds"]) == seeds
        and tuple(cfg["models"]) == models
        and cfg["tasks"] == [prefix + t for t in tasks],
        "Wrong design",
    )
    trials = dict(rows(report / "trials.csv"))
    require(
        {k for k, r in trials.items() if r["status"] != "ok"} == diagnostics.keys(),
        "Missing or unexpected failed fit",
    )
    data = {k: {} for k in trials}

    def reports():
        yield from rows(report / "metrics.csv")
        for key, table in diagnostics.items():
            for split, scores in table.items():
                for metric, value in scores.items():
                    yield key, dict(split=split, metric=metric, value=value)

    for key, row in reports():
        k = row["split"]
        if row["metric"] == "peak":
            continue
        label = {"rmse": k, "zero": "zero_" + k, "consistency": "consistency"}[row["metric"]]
        val = float(row["value"])
        require(label not in data[key] and 0 <= val < math.inf, "Invalid metric")
        data[key][label] = val
    result = {}
    for (t, m, s), r in trials.items():
        d = data[t, m, s]
        ok = d["id"] < 0.5 * d["zero_id"]
        require(set(d) == set(metrics), "Missing metric")
        if r["status"] == "ok":
            require(
                d[primary] == float(r["primary"]) and (r["id_ok"] == "True") == ok,
                "Mismatched score",
            )
        result[t.removeprefix(prefix), m, s] = d | dict(
            id_ok=ok, first=r["status"] == "ok" and r["attempt"] == "1"
        )
    require(set(result) == set(product(tasks, models, seeds)), "Incomplete trial bank")
    return result


def panels(source, models, seeds, *, groups=PANELS, metrics=METRICS):
    data, means = {}, []
    for panel, m in product(groups, models):
        group = []
        for s in seeds:
            rows0 = [source[t, m, s] for t in groups[panel]]
            d = {k: math.sqrt(fmean(v[k] ** 2 for v in rows0)) for k in metrics}
            d.update({k: all(v[k] for v in rows0) for k in ("first", "id_ok")})
            data[panel, m, s] = d
            group.append(d)
        means.append(
            dict(
                panel=panel,
                model=m,
                n=len(group),
                qualified=sum(d["first"] and d["id_ok"] for d in group),
                **{k: fmean(d[k] for d in group) for k in metrics},
            )
        )
    return data, means


def interaction(data, seeds):
    tests, draws = [], []
    for family, m in product((*FAMILIES, "all"), HYBRIDS):
        tag = dict(family=family, model=m)
        start = len(draws)
        for s in seeds:
            gain = {}
            good = True
            for d in DIRECTIONS:
                key = d if family == "all" else family + "_" + d
                a, b = data[key, m, s], data[key, "field", s]
                gain[d] = b["switch"] - a["switch"]
                good = good and all(v["id_ok"] and v["first"] for v in (a, b))
            draws.append(
                tag | dict(seed=s, qualified=good, benefit=gain["oblique"] - gain["unit"], **gain)
            )
        g = draws[start:]
        stats = statistics([d["benefit"] for d in g], sum(d["qualified"] for d in g))
        tests.append(tag | {k: fmean(d[k] for d in g) for k in DIRECTIONS} | stats)
    return tests, draws


def compute(data, seeds=SEEDS):
    tests, draws = compare(data, seeds, PANELS, MODELS, tuple(pairs()))
    inter, paired = interaction(data, seeds)
    margins = [dict(p=r["margin_p"]) for r in tests]
    family = tests + margins + inter
    require(len(tests) == 352 and len(inter) == 20 and len(family) == 724, "Incorrect family")
    holm(family)
    for r, q in zip(tests, margins, strict=True):
        r["margin_p_holm"] = q["p_holm"]
        r["direction"] = direction(r)
        r["excess"] = direction(r, "margin_")
        r["both"] = bool(r["direction"] and r["direction"] == r["excess"])
    for r in inter:
        v = r["benefit"]
        sg = 1 if v > 0.0 else -1
        relevant = r["wins"] if sg > 0 else r["n"] - r["wins"] - r["ties"]
        passes = (
            r["n"] == r["qualified"]
            and relevant > r["n"] / 2
            and abs(v) >= 0.01
            and r["p_holm"] <= 0.05
            and (r["low"] > 0 if sg > 0 else r["high"] < 0)
        )
        r["direction"] = sg if passes else 0
    return tests, draws, inter, paired


if __name__ == "__main__":
    for name, seeds in (("planar_pilot", (54991,)), (PARENT, SEEDS)):
        folder = OUT / name
        data, means = panels(load(folder, seeds), MODELS, seeds)
        write_csv(folder / "means.csv", means)
    tests, draws, inter, paired = compute(data)
    for name, result in (
        ("contrasts", tests),
        ("contrast_seeds", draws),
        ("interactions", inter),
        ("interaction_seeds", paired),
    ):
        write_csv(folder / (name + ".csv"), result)
    for group in (tests, inter):
        print(
            len(group),
            sum(r["qualified"] == len(SEEDS) for r in group),
            [sum(r["direction"] == v for r in group) for v in (-1, 0, 1)],
        )
