"""Compare estimators on shared inputs and within the joint short-error and response gates."""

import json
import math
from itertools import product
from statistics import fmean

from harness.storage import require
from scripts import curves_identification as study, curves_summary as base
from scripts.compare import write_csv
from scripts.mixing_active_summary import tables
from scripts.sweep_summary import OUT

METRICS = ("id", "response_id", "mixed", "response_mixed", "m24", "other", "joint", "margin")


def pairs():
    yield "moment", "first"
    yield "filtered", "moment"
    for a in ("filtered", "low", "cold", "warm"):
        yield "smooth", a
    yield "select", "smooth"
    yield "select", "low"
    for m in study.FITTED:
        yield m, "cross7"
        yield "soft_" + m, m
    yield "soft_select", "soft_smooth"
    yield "soft_select", "cross7"


def collect(name, parent, seeds):
    data = base.read(parent, seeds, base.MODELS, {})
    identity = json.loads((OUT / parent / "plan.json").read_text())["identity"]
    stat, scores = {}, {}
    for s in seeds:
        path = OUT / name / str(s)
        meta = json.loads((path / "manifest.json").read_text())
        require(
            meta["study"] == identity
            and meta["seed"] == s
            and set(meta["keys"]) == set(base.PANELS),
            "Wrong parent",
        )
        for r in tables(path, meta, "estimates"):
            p, m = r["panel"], r["method"]
            key = p, m, s
            vals = {
                k: float(r[k])
                for k in (
                    "train_rmse",
                    "field",
                    "tangent",
                    "wrong",
                    "coefficients",
                    "evaluations",
                    "fit_s",
                )
            }
            require(
                key not in stat
                and int(r["seed"]) == s
                and vals["wrong"] in (0, 2, 4)
                and all(0 <= v < math.inf for v in vals.values())
                and 0 < vals["coefficients"] <= 300,
                "Invalid estimate",
            )
            stat[key] = vals
        for r in tables(path, meta, "scores"):
            p, h, k = r["panel"], r["head"], r["split"]
            key = p, h, s, k
            ref = data[p, "cross7", s]["zero_" + k]
            v = {m: float(r[m]) for m in ("rmse", "response", "max_gap")}
            require(
                key not in scores
                and int(r["seed"]) == s
                and r["method"] == h.removeprefix("soft_")
                and math.isclose(float(r["zero"]), ref, rel_tol=1e-12)
                and 0 <= v["rmse"] < math.inf
                and -math.inf < v["response"] <= 1
                and 0 <= v["max_gap"] < math.inf,
                "Wrong or nonfinite forecast",
            )
            scores[key] = v
    require(len(stat) == 48 * len(seeds) and len(scores) == 702 * len(seeds), "Missing tests")
    means = []
    for p, h in product(base.PANELS, study.HEADS):
        fits = [stat[p, h.removeprefix("soft_"), s] for s in seeds]
        group = []
        for s in seeds:
            record = {}
            for k in base.SPLITS:
                row = scores[p, h, s, k]
                record[k] = row["rmse"]
                record["response_" + k] = row["response"]
            ok = (
                record["id"] < 0.5 * data[p, "cross7", s]["zero_id"]
                and record["response_id"] >= 0.10
            )
            record.update(margin=record["mixed"] - record["id"], failed=False, eligible=ok)
            group.append(record)
            data[p, h, s] = record
        means.append(
            dict(
                panel=p,
                model=h,
                n=len(seeds),
                wrong=sum(r["wrong"] > 0 for r in fits),
                eligible=sum(r["eligible"] for r in group),
                max_gap=max(scores[p, h, s, k]["max_gap"] for s, k in product(seeds, base.SPLITS)),
            )
            | {k: fmean(r[k] for r in fits) for k in fits[0] if k != "wrong"}
            | {k: fmean(r[k] for r in group) for k in group[0] if k not in ("failed", "eligible")}
        )
    write_csv(OUT / name / "means.csv", means)
    return data


if __name__ == "__main__":
    collect(study.PILOT, "curves_pilot", (61092,))
    data = collect(study.FULL, "curves_replication", study.SEEDS)
    for name, rows in zip(
        ("contrasts", "contrast_seeds"),
        base.matched(data, study.SEEDS, list(pairs()), METRICS, 960),
        strict=True,
    ):
        write_csv(OUT / study.FULL / (name + ".csv"), rows)
        print(name, len(rows))
