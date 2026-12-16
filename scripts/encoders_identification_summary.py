"""Verify all score and transfer claims before comparing fits to the gradient controls."""

import csv
import json
import math
from itertools import combinations, product
from statistics import mean, median

from harness.storage import require
from scripts import encoders_identification as study, encoders_summary as base
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from study.run import file_hash

main, prior = base.main, base.prior
METHODS = tuple(p + m for p, m in product(prior.PREFIX.values(), study.METHODS))
METRICS = base.METRICS + ("subspace", "metric", "sensor", "train")


def comparisons():
    for (a, b), m in product(combinations(main.ORDERS, 2), METHODS):
        yield b, m, a, m
    for d in main.ORDERS:
        for p in prior.PREFIX.values():
            for a, b in (
                ("control", "raw"),
                ("fixed", "control"),
                ("oracle", "fixed"),
                ("warm", "fixed"),
                ("warm", "oracle"),
                ("warm", "free"),
                ("warm", "spectral"),
                ("warm", "cold"),
                ("spectral", "cold"),
                ("warm_twice", "warm"),
                ("cold_twice", "cold"),
                ("warm_twice", "cold_twice"),
                ("warm_twice", "oracle"),
                ("cold", "control"),
            ):
                yield d, p + a, d, p + b
        for m in ("liquid", "swiglu", "gru", "head_liquid", "mlp", "orthogonal"):
            yield d, "clean_warm", d, m
        yield d, "clean_cold", d, "orthogonal"
        yield d, "clean_free", d, "free"


def compute(data, seeds=study.SEEDS):
    pairs = list(comparisons())
    require(
        len(pairs) == len(set(pairs)) == 168
        and set(data) == set(product(main.PANELS, main.ORDERS, base.MODELS + METHODS, seeds)),
        "Missing experiment",
    )
    tests, draws = main.compare(data, seeds, pairs, extra=base.EXTRA)
    more, changes = prior.extra(data, seeds, METHODS)
    require(len(tests) == 3360 and len(more) == 160, "Wrong family size")
    prior.decide(tests, more)
    return tests, draws, more, changes


def read(parent, name, seeds):
    original, _ = base.read(parent, seeds)
    study_id = json.loads((OUT / parent / "plan.json").read_text())["identity"]
    with (OUT / parent / "report/metrics.csv").open() as f:
        zero = {
            (r["task"].removeprefix("encoders_"), int(r["seed"]), "zero_" + r["split"]): float(
                r["value"]
            )
            for r in csv.DictReader(f)
            if r["model"] == "swiglu" and r["metric"] == "zero"
        }
    rows, pairs, exposed = {}, {}, []
    for s in seeds:
        folder = OUT / name / str(s)
        meta = json.loads((folder / "manifest.json").read_text())
        require((meta["seed"], meta["study"]) == (s, study_id), "Wrong observation bank")

        def records(key):
            path = folder / (key + ".csv")
            require(file_hash(path) == meta["files"][path.name], "Changed table")
            with path.open() as f:
                return list(csv.DictReader(f))

        slots = {}
        expected = product(main.ORDERS, study.rec.NOISE, main.SYSTEMS, study.METHODS)
        for r, (d, noise, n, m) in zip(records("scores"), expected, strict=True):
            task = n + "_" + d
            model = prior.PREFIX[noise] + m
            key = meta["keys"][d][n]["train"]
            slot = slots.setdefault(d, {}).setdefault((noise, key), len(slots[d]))
            require(
                (
                    int(r["seed"]),
                    r["policy"],
                    r["system"],
                    float(r["noise"]),
                    r["model"],
                    r["train_key"],
                    int(r["slot"]),
                )
                == (s, d, n, noise, m, key, slot),
                "Model or input mismatch",
            )
            x = {k: float(r[k]) for k in METRICS}
            ok = x["id"] < 0.5 * x["zero_id"]
            require(
                r["first"] == "True"
                and r["id_ok"] == str(ok)
                and all(0 <= v < math.inf for v in x.values())
                and all(v == zero[task, s, k] for k, v in x.items() if k.startswith("zero_"))
                and x["consistency"] < 1e-10
                and float(r["double"]) <= 1e-10
                and float(r["single"]) <= 2e-4
                and (m == "free" or x["metric"] < 1e-10)
                and (m != "oracle" or x["subspace"] < 1e-10)
                and (
                    0 <= float(r["max_gap"]) <= 0.00005**2
                    if m in ("control", "raw")
                    else 0 <= int(r["accepted"]) <= 128
                ),
                "Invalid fit",
            )
            rows[task, model, s] = x | dict(first=True, id_ok=ok)
            if (
                n in main.PANELS["dense"]
                or d == "four"
                or (d == "three" and n in main.PANELS["sign"])
            ):
                exposed.append(
                    dict(
                        seed=s,
                        policy=d,
                        system=n,
                        model=model,
                        id_ok=ok,
                        above_point_one=x["probe"] > 0.1,
                        **x,
                    )
                )
        require([len(slots[d]) for d in main.ORDERS] == [8, 10, 12], "Wrong number of unique fits")
        expected = product(main.ORDERS, study.rec.NOISE, main.PAIRS, study.METHODS)
        for r, (d, noise, p, m) in zip(records("pairs"), expected, strict=True):
            blind = d == "two" or (d == "three" and p == "damping")
            require(
                (int(r["seed"]), r["policy"], r["pair"], float(r["noise"]), r["model"], r["blind"])
                == (s, d, p, noise, m, str(blind)),
                "Unexpected decomposition",
            )
            pairs[p, d, prior.PREFIX[noise] + m, s] = r
    data, summary = prior.aggregate(original, rows, pairs, METHODS, seeds, METRICS)
    return data, summary, exposed


def tails(exposed, seeds):
    for m in METHODS:
        cases = [r for r in exposed if r["model"] == m]
        require(len(cases) == len(seeds) * 12, "Missing exposed case")
        row = dict(model=m, n=len(cases), active=sum(r["id_ok"] for r in cases))
        for k in ("probe", "joint", "outer", "subspace", "chain"):
            vals = [r[k] for r in cases]
            row[k] = mean(vals)
            row[k + "_median"] = median(vals)
            row[k + "_max"] = max(vals)
            row[k + "_over"] = sum(v > 0.1 for v in vals)
        yield row


def summarize(parent, name, seeds):
    data, summary, exposed = read(parent, name, seeds)
    write_csv(OUT / name / "means.csv", summary)
    write_csv(OUT / name / "exposed.csv", exposed)
    write_csv(OUT / name / "tails.csv", list(tails(exposed, seeds)))
    return data


if __name__ == "__main__":
    summarize("encoders_pilot", study.PILOT, (57991,))
    data = summarize("encoders_replication", study.FULL, study.SEEDS)
    for key, rows in zip(
        ("contrasts", "contrast_seeds", "thresholds", "threshold_seeds"), compute(data), strict=True
    ):
        write_csv(OUT / study.FULL / (key + ".csv"), rows)
        print(key, len(rows))
