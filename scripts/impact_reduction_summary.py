"""What fraction of the learned velocity error comes from conditioning on history?"""

import csv
import json
import math
from itertools import product
from statistics import fmean

from harness.storage import require
from scripts import impact_reduction as study
from scripts import impact_summary as parent
from scripts.compare import holm, write_csv
from scripts.mixing_active_summary import tables
from scripts.orbit_contrasts import statistics
from scripts.sweep_summary import OUT

p = study.p
PANELS = tuple(product(study.i.m.AMPLITUDES, study.i.DESIGNS))
VARIANTS = tuple((m, k) for m in p.PARENTS for k in study.options(m))


def aggregate(name, source, seeds):
    with (OUT / source / "report" / "trials.csv").open() as f:
        passed = {
            (r["task"], r["model"], int(r["seed"])): r["status"] == "ok"
            and r["attempt"] == "1"
            and r["id_ok"] == "True"
            for r in csv.DictReader(f)
        }
    with (OUT / source / "report" / "metrics.csv").open() as f:
        for r in csv.DictReader(f):
            if r["metric"] == "response" and r["split"] == "id":
                key = r["task"], r["model"], int(r["seed"])
                passed[key] &= float(r["value"]) >= 0.1
    parent_id = json.loads((OUT / source / "plan.json").read_text())["identity"]
    fits, scores, zeros = {}, {}, {}
    for s in seeds:
        root = OUT / name / str(s)
        manifest = json.loads((root / "manifest.json").read_text())
        require(
            manifest["seed"] == s
            and manifest["study"] == parent_id
            and manifest["pairs"] == p.PAIRS,
            "Wrong test bank",
        )
        # The fresh test words depend only on seed and law.
        for a in study.i.m.AMPLITUDES:
            x, _ = study.r.sample(s, study.i.m.AMPLITUDES[a], p.PAIRS)
            y = study.i.m.observe(x[:, :, :4].reshape(-1, 4, 12), study.i.m.phases(s))
            zeros[a, s] = float((y**2).mean() ** 0.5)
        for r in tables(root, manifest, "estimates"):
            a, d, m = r["panel"], r["design"], r["model"]
            key = a, d, m, s
            val = {k: float(r[k]) for k in ("context", "bias", "local")}
            require(
                key not in fits
                and int(r["seed"]) == s
                and val["local"] > 0
                and math.isclose(val["bias"] + val["context"], val["local"], rel_tol=1e-10),
                "Changed decomposition",
            )
            fits[key] = val | dict(
                fraction=val["context"] / val["local"],
                missed_axes=int(r["missed_axes"]),
                parent=passed[f"impact_{a}_{d}", m, s],
            )
        for r in tables(root, manifest, "scores"):
            key = r["panel"], r["design"], r["model"], r["head"], r["test"], int(r["t"]), s
            record = {k: float(r[k]) for k in ("mse", "rmse", "response", "error", "max_gap")}
            require(
                key not in scores
                and int(r["seed"]) == s
                and record["max_gap"] < 1e-4
                and math.isclose(record["mse"], record["rmse"] ** 2)
                and record["response"] <= 1,
                "Invalid forecast",
            )
            scores[key] = record
    require(len(fits) == 36 * len(seeds) and len(scores) == 1584 * len(seeds), "Missing pairs")
    means, errors = [], []
    for (a, d), m in product(PANELS, p.PARENTS):
        group = [fits[a, d, m, s] for s in seeds]
        tag = dict(panel=a, design=d, model=m, n=len(seeds))
        errors.append(
            tag
            | {k: fmean(r[k] for r in group) for k in ("context", "local", "bias", "fraction")}
            | {k: sum(r[k] for r in group) for k in ("missed_axes", "parent")}
        )
        for h, b, t in product(study.options(m), study.i.m.AMPLITUDES, p.TIMES):
            records = []
            for s in seeds:
                r = scores[a, d, m, h, b, t, s]
                short = scores[a, d, m, h, a, 4, s]
                r["parent"] = fits[a, d, m, s]["parent"]
                r["eligible"] = (
                    r["parent"] and short["response"] >= 0.1 and short["rmse"] < 0.5 * zeros[a, s]
                )
                records.append(r)
            means.append(
                tag
                | dict(
                    head=h,
                    test=b,
                    t=t,
                    qualified=sum(x["eligible"] for x in records),
                    max_gap=max(x["max_gap"] for x in records),
                )
                | {k: fmean(x[k] for x in records) for k in ("rmse", "response", "mse", "error")}
            )
    write_csv(OUT / name / "means.csv", means)
    write_csv(OUT / name / "local.csv", errors)
    return scores


def comparisons():
    chain = (("circle", "block"), ("unit", "circle"), ("unit", "native"))
    for m in p.NETS:
        for k, c in (
            *chain,
            ("mean", "native"),
            ("mean", "first"),
            ("mean", "last"),
            ("block", "mean"),
            ("unit", "mean"),
        ):
            yield m, k, m, c
        yield m, "unit", "table_live", "unit"
        yield m, "unit", "tied", "native"
    for k, c in (*chain, ("block", "native")):
        yield "table_live", k, "table_live", c
    yield "table_live", "unit", "tied", "native"


def compare(data, seeds=study.SEEDS):
    roster = list(comparisons())
    require(len(roster) == len(set(roster)) == 45, "Unexpected comparisons")
    tests, draws = [], []
    for (a, d), b, (m, h, c, k) in product(PANELS, study.i.m.AMPLITUDES, roster):
        tag = dict(panel=a, design=d, test=b, model=m, head=h, control=c, control_head=k)
        for metric, t in (("rmse", 4), ("rmse", 16), ("rmse", 32), ("response", 16)):
            scenario = tag | dict(metric=metric, t=t)
            group = []
            for seed in seeds:
                x, y = [data[a, d, v, w, b, t, seed] for v, w in ((m, h), (c, k))]
                key = "parent" if t == 4 and a == b else "eligible"
                diff = (x[metric] - y[metric]) * (1 if metric == "response" else -1)
                group.append(
                    scenario
                    | dict(
                        seed=seed,
                        left=x[metric],
                        right=y[metric],
                        gap=diff,
                        qualified=x[key] and y[key],
                    )
                )
            draws.extend(group)
            tests.append(
                scenario
                | dict(
                    candidate=fmean(q["left"] for q in group),
                    baseline=fmean(q["right"] for q in group),
                )
                | statistics([r["gap"] for r in group], sum(q["qualified"] for q in group))
            )
    holm(tests)
    for r in tests:
        r["direction"] = parent.decision(
            r | dict(metric="response_mixed" if r["metric"] == "response" else "mixed")
        )
    return tests, draws


if __name__ == "__main__":
    aggregate(study.PILOT, "impact_pilot", (60091,))
    scores = aggregate(study.FULL, "impact_replication", study.SEEDS)
    for table, records in zip(("contrasts", "contrast_seeds"), compare(scores), strict=True):
        write_csv(OUT / study.FULL / (table + ".csv"), records)
        print(table, len(records))
