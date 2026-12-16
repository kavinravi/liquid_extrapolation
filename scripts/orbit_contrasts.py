"""Test the 926 prespecified duration and architecture contrasts on independent systems."""

import json
import math
from itertools import product
from statistics import fmean

import numpy as np
from scipy.stats import binomtest, t

from harness.storage import require
from orbits import DESIGNS, SPLITS
from scripts.compare import holm, write_csv
from scripts.exposure_contrasts import rows
from scripts.sweep_summary import OUT, index

NAME = "orbit_replication"
SEEDS = tuple(range(44001, 44025))
PANELS = {"twins": ("plus", "minus"), "moving": ("moving",), "two": ("two",)}
ENDPOINTS = SPLITS[1:]


def load(name):
    report = OUT / name / "report"
    idx = index(report)
    require(
        idx["planned"] == idx["complete"] == idx["replayed"] and idx["max_abs"] == 0,
        "Incomplete or unreplayed panel",
    )
    cfg = json.loads((report / "study.json").read_text())["config"]
    data = dict(rows(report / "trials.csv"))
    pending = set(product(data, ENDPOINTS, ("rmse", "zero")))
    for key, r in rows(report / "metrics.csv"):
        metric, split = r["metric"], r["split"]
        if metric not in ("rmse", "zero"):
            continue
        pending.remove((key, split, metric))
        v = float(r["value"])
        require(0 <= v < math.inf and r["study_id"] == idx["id"], "Invalid endpoint")
        data[key][("" if metric == "rmse" else "zero_") + split] = v
    require(not pending and len(data) == idx["planned"], "Missing scores")
    for r in data.values():
        require(
            r["short"] == float(r["primary"])
            and (r["id"] < r["zero_id"] / 2) == (r["id_ok"] == "True"),
            "Endpoint mismatch",
        )
    return cfg, data


def pool(group):
    scores = {
        k: math.sqrt(fmean(r[k] ** 2 for r in group)) for s in ENDPOINTS for k in (s, "zero_" + s)
    }
    return dict(
        **scores,
        id_ok=all(r["id_ok"] == "True" for r in group),
        first=all(r["attempt"] == "1" for r in group),
    )


def contrasts(models):
    yield "learned_4", "physical_4"
    yield "learned_2", "physical_2"
    for rule in ("learned", "physical", "fourier", "average"):
        yield rule + "_4", rule + "_2"
    for label in ("2", "4", "small_4"):
        yield "average_" + label, "fourier_" + label
    for m in models:
        if m not in ("learned_4", "physical_4", "learned_2"):
            yield "learned_4", m
    yield "consistent", "direct"
    yield "liquid", "gru"
    yield "liquid", "swiglu"
    yield "cfc", "gru"
    yield "joint", "relax"
    yield "joint", "speed"


def comparisons(models):
    roster = tuple(contrasts(models))
    require(len(set(roster)) == len(roster) == 34, "Wrong model pairs")
    for panel, design, (m, c) in product(PANELS, DESIGNS, roster):
        yield panel, design, m, design, c
    for d, e in (
        ("quarter", "half"),
        ("pair", "half"),
        ("spread", "half"),
        ("spread", "quarter"),
        ("spread", "pair"),
    ):
        for m in models:
            yield "twins", d, m, e, m


def statistics(values, qualified):
    x = np.asarray(values, float)
    n = len(x)
    require(
        x.shape == (n,) and 2 <= n and 0 <= qualified <= n and np.isfinite(x).all(),
        "Missing or invalid pair",
    )
    wins = int((x > 0).sum())
    ties = int((x == 0).sum())
    p = binomtest(wins, n - ties).pvalue if ties < n else 1.0
    h = t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return dict(
        n=n,
        qualified=qualified,
        wins=wins,
        ties=ties,
        benefit=x.mean(),
        low=x.mean() - h,
        high=x.mean() + h,
        raw_p=p,
        p=p if qualified == n else 1.0,
    )


def passes(r):
    return bool(
        r["qualified"] == r["n"]
        and r["wins"] > r["n"] / 2
        and r["benefit"] >= 0.001
        and r["low"] > 0
        and r["p_holm"] <= 0.05
    )


def paired(roster, data, seeds):
    pairs, tests, margins = [], [], {}
    for panel, d, m, e, c in roster:
        tags = dict(panel=panel, design=d, model=m, control_design=e, control=c)
        group = []
        for s in seeds:
            a, b = data[panel, d, m, s], data[panel, e, c, s]
            require(
                a["zero_short"] == b["zero_short"] and (d != e or a["zero_id"] == b["zero_id"]),
                "Different evaluation sets",
            )
            benefit = b["short"] - a["short"]
            row = tags | dict(
                seed=s,
                candidate=a["short"],
                baseline=b["short"],
                zero=a["zero_short"],
                benefit=benefit,
                candidate_id=a["id"],
                control_id=b["id"],
                id_ok=a["id_ok"] and b["id_ok"],
                first=a["first"] and b["first"],
            )
            if d == e:
                row["margin"] = benefit - (b["id"] - a["id"])
            group.append(row)
        pairs.extend(group)
        q = sum(r["id_ok"] and r["first"] for r in group)
        means = {
            k: fmean(r[k] for r in group)
            for k in ("candidate", "baseline", "zero", "candidate_id", "control_id")
        }
        if d == e:
            margins[len(tests)] = statistics([r["margin"] for r in group], q)
        tests.append(tags | means | statistics([r["benefit"] for r in group], q))
    holm(tests + list(margins.values()))
    for i, r in enumerate(tests):
        r["passes"] = bool(passes(r) and r["benefit"] >= 0.1 * r["baseline"])
        if i in margins:
            margin = margins[i]
            r["larger"] = r["passes"] and passes(margin)
            r.update({"margin_" + k: v for k, v in margin.items()})
    return tests, pairs


def compute(cfg, trials):
    models = cfg["models"]
    tasks = {f"orbits_{f}_{d}" for family in PANELS.values() for f, d in product(family, DESIGNS)}
    require(
        tuple(cfg["seeds"]) == SEEDS
        and len(models) == 22
        and set(cfg["tasks"]) == tasks
        and set(trials) == set(product(tasks, models, SEEDS)),
        "Wrong systems",
    )
    data, scores = {}, []
    for p, d, m, s in product(PANELS, DESIGNS, models, SEEDS):
        group = [trials[f"orbits_{f}_{d}", m, s] for f in PANELS[p]]
        data[p, d, m, s] = row = pool(group)
        scores.append(dict(panel=p, design=d, model=m, seed=s, **row))
    tests, pairs = paired(comparisons(models), data, SEEDS)
    require(len(tests) == 518 and sum("larger" in r for r in tests) == 408, "Wrong family")
    return tests, pairs, scores


if __name__ == "__main__":
    tests, pairs, scores = compute(*load(NAME))
    for stem, table in (("contrasts", tests), ("contrast_seeds", pairs), ("panels", scores)):
        write_csv(OUT / NAME / (stem + ".csv"), table)
    print(
        len(tests),
        len(pairs),
        sum(r["passes"] for r in tests),
        sum(r.get("larger", False) for r in tests),
    )
