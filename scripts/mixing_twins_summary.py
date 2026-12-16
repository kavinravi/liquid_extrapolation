"""Compare command response on the same held starts, words and terminal questions."""

import csv
from collections import defaultdict
import json
from itertools import product
from statistics import fmean
from math import sqrt

from harness.storage import require
from scripts import mixing_twins as t
from scripts.compare import write_csv, holm
from scripts.mixing_active_summary import tables
from scripts.orbit_contrasts import statistics
from scripts.sweep_summary import OUT

TASKS = tuple(t.m.AMPLITUDES)
KEYS = tuple(("pair", i) for i in t.r.LENGTHS) + tuple(("one", i) for i in t.r.INTERVENE)


def aggregate(folder, parent, seeds):
    scores, grades, spectra = {}, {}, defaultdict(list)
    with (OUT / parent / "report" / "trials.csv").open() as f:
        status = {
            (int(v["seed"]), v["task"].removeprefix("mixing_"), v["model"]): (
                v["status"],
                v["id_ok"] == "True",
            )
            for v in csv.DictReader(f)
        }
    for seed in seeds:
        root = OUT / folder / str(seed)
        meta = json.loads((root / "manifest.json").read_text())
        require(meta["seed"] == seed and meta["pairs"] == t.r.CASES, "Wrong test group")
        for r in tables(root, meta, "scores"):
            panel, model = r["panel"], r["model"]
            base = (seed, panel, model)
            key = (*base, r["changed"], int(r["t"]))
            actual, grade = status.get(base, ("analytic", True))
            values = {
                k: float(r[k])
                for k in ("truth", "mse", "target", "predicted", "cross", "error", "fraction")
            }
            require(
                key not in scores
                and int(r["seed"]) == seed
                and actual == r["status"]
                and values["target"] > 0
                and values["error"] >= 0
                and values["mse"] >= 0
                and abs(values["fraction"] - 1 + values["error"] / values["target"]) < 1e-12,
                "Invalid response",
            )
            scores[key] = values
            grades[base] = (actual != "failed", grade)
        for r in tables(root, meta, "spectra"):
            key = r["panel"], r["model"], int(r["order"])
            require(
                int(r["seed"]) == seed and len(spectra[key]) == seeds.index(seed),
                "Incomplete effects",
            )
            spectra[key].append(
                {k: float(r[k]) for k in ("target", "predicted", "cross", "residual")}
            )
    require(
        len(scores) == 414 * len(seeds)
        and len(spectra) == 230
        and all(len(v) == len(seeds) for v in spectra.values()),
        "Incomplete test",
    )
    means, parts = [], []
    for panel, model in product(TASKS, t.NAMES):
        eligible = [grades[s, panel, model] for s in seeds]
        tag = dict(
            panel=panel,
            model=model,
            n=len(seeds),
            completed=sum(a for a, b in eligible),
            id_pass=sum(b for a, b in eligible) if model not in t.r.CONTROLS else "",
            response_pass=sum(scores[s, panel, model, "pair", 4]["fraction"] >= 0.1 for s in seeds),
        )
        for kind, n in KEYS:
            group = [scores[s, panel, model, kind, n] for s in seeds]
            record = {k: fmean(q[k] for q in group) for k in group[0]}
            means.append(tag | dict(changed=kind, t=n, rmse=sqrt(record["mse"]), **record))
        for k in range(5):
            data = spectra[panel, model, k]
            parts.append(
                tag | dict(order=k, **{key: fmean(r[key] for r in data) for key in data[0]})
            )
    write_csv(OUT / folder / "means.csv", means)
    write_csv(OUT / folder / "interactions.csv", parts)
    return scores, grades


def comparisons():
    for name in t.models.MODELS:
        for k in ("minimum", "start"):
            yield name, k, "pair", 4
    pairs = [("liquid", a) for a in t.models.GENERIC if a != "liquid"]
    pairs.extend(("tied", a) for a in t.models.MODELS if a != "tied")
    pairs.extend(("additive", a) for a in t.models.MODELS)
    yield from ((*p, kind, n) for p, kind, n in product(pairs, ("pair", "one"), t.r.INTERVENE))


def tests(scores, grades, seeds=t.SEEDS):
    rows, draws = [], []
    roster = list(comparisons())
    require(len(set(roster)) == len(roster) == 294, "Wrong criteria")
    for panel, (a, b, kind, n) in product(TASKS, roster):
        meta = dict(panel=panel, candidate=a, control=b, changed=kind, t=n)
        x, y, q = [], [], 0
        for seed in seeds:

            def get(m):
                if m == "minimum":
                    return 0.1, True
                key = (seed, panel, m)
                complete, id_ok = grades[key]
                active = scores[(*key, "pair", 4)]["fraction"] >= 0.1
                passed = complete and (n == 4 or m in t.r.CONTROLS or (active and id_ok))
                return scores[(*key, kind, n)]["fraction"], passed

            u, p = get(a)
            v, r = get(b)
            x.append(u)
            y.append(v)
            q += int(p and r)
            draws.append(meta | dict(seed=seed, left=u, right=v, qualified=p and r, gap=u - v))
        rows.append(
            meta
            | dict(left=fmean(x), right=fmean(y))
            | statistics([u - v for u, v in zip(x, y, strict=True)], q)
        )
    holm(rows)
    for r in rows:
        sign = 1 if r["benefit"] > 0 else -1
        count = r["wins"] if sign == 1 else r["n"] - r["wins"] - r["ties"]
        ok = (
            r["qualified"] == r["n"]
            and count > r["n"] / 2
            and abs(r["benefit"]) >= 0.01
            and (r["low"] > 0 if sign > 0 else r["high"] < 0)
            and r["p_holm"] <= 0.05
        )
        r["direction"] = sign if ok else 0
    return rows, draws


if __name__ == "__main__":
    aggregate(t.PILOT, "mixing_pilot", (59091,))
    out = tests(*aggregate(t.FULL, "mixing_replication", t.SEEDS))
    for name, rows in zip(("contrasts", "contrast_seeds"), out, strict=True):
        write_csv(OUT / t.FULL / (name + ".csv"), rows)
        print(name, len(rows))
