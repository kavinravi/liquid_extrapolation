"""Compare weak estimation, sensor refitting and the location of the information threshold."""

import csv
import json
import math
from itertools import combinations, product
from statistics import fmean

from harness.storage import require
from scripts import motifs_summary as main, motifs_recovery as study
from scripts.compare import holm, write_csv
from scripts.motifs_recovery_replication import NAME, PARENT, SEEDS
from scripts.orbit_contrasts import statistics
from scripts.sweep_summary import OUT
from scripts.turn_contrasts import direction
from study.run import file_hash

ORDERS = main.ORDERS
PREFIX = {0.0: "clean_", 0.1: "noisy_"}
METHODS = tuple(p + m + "_" + h for p, m, h in product(PREFIX.values(), study.METHODS, study.HEADS))
ALL = main.MODELS + METHODS
CHANGES = {
    "sign": {"sign": (1, -2, 1)},
    "damping": {"damping": (-1, 2, -1)},
    "interaction": {"sign": (1, -2, 1), "damping": (-1, 2, -1)},
    "sign_dense": {"sign": (1, -1, 0), "dense": (-1, 1, 0)},
    "damping_dense": {"damping": (0, 1, -1), "dense": (0, -1, 1)},
}


def comparisons():
    for (a, b), m in product(combinations(ORDERS, 2), METHODS):
        yield b, m, a, m
    for d in ORDERS:
        for p in PREFIX.values():
            for h in study.HEADS:
                for a, b in (
                    ("control_skew", "raw_skew"),
                    ("control_contraction", "raw_contraction"),
                    ("control_contraction", "control_skew"),
                    ("raw_contraction", "raw_skew"),
                ):
                    yield d, p + a + "_" + h, d, p + b + "_" + h
            for m in study.METHODS:
                yield d, p + m + "_refit", d, p + m + "_peel"
        for b in ("swiglu", "gru", "liquid", "read_liquid", "skew", "one", "full"):
            yield d, "clean_control_contraction_peel", d, b
        yield d, "clean_control_skew_peel", d, "skew"


def tables(folder, seed, study_id, zero):
    meta = json.loads((folder / "manifest.json").read_text())
    require(meta["study"] == study_id and meta["seed"] == seed, "Wrong measurement source")

    def read(name):
        path = folder / (name + ".csv")
        require(meta["files"][path.name] == file_hash(path), "Changed recovery table")
        with path.open() as f:
            return list(csv.DictReader(f))

    data, errors = {}, {}
    first = product(ORDERS, study.METHODS, study.NOISE, main.SYSTEMS, study.HEADS)
    for r, (d, m, n, system, h) in zip(read("scores"), first, strict=True):
        k = system + "_" + d
        model = PREFIX[n] + m + "_" + h
        base = zero[k, seed]
        x = {j: base[j] if j.startswith("zero_") else float(r[j]) for j in main.METRICS}
        ok = x["id"] < 0.5 * x["zero_id"]
        require(
            (
                r["policy"],
                r["method"],
                float(r["noise"]),
                r["system"],
                r["head"],
                r["id_ok"],
                int(r["seed"]),
                r["train_key"],
            )
            == (d, m, n, system, h, str(ok), seed, meta["keys"][d][system]["train"])
            and 0 <= float(r["max_gap"]) <= 2.51e-9
            and x["consistency"] < 1e-10
            and all(0 <= v < math.inf for v in x.values()),
            "Invalid forecast",
        )
        data[k, model, seed] = x | dict(first=True, id_ok=ok)
    second = product(ORDERS, study.METHODS, main.PAIRS, study.NOISE, study.HEADS)
    for r, (d, m, p, n, h) in zip(read("pairs"), second, strict=True):
        blind = d == "two" or (p == "damping" and d == "three")
        require(
            (
                r["policy"],
                r["method"],
                r["pair"],
                float(r["noise"]),
                r["head"],
                int(r["seed"]),
                r["blind"],
            )
            == (d, m, p, n, h, seed, str(blind)),
            "Wrong recovery pair",
        )
        errors[p, d, PREFIX[n] + m + "_" + h, seed] = r
    return data, errors


def read(parent, name, seeds, *, loader=tables, methods=METHODS):
    original, _ = main.read(parent, seeds)
    folder = OUT / parent
    study_id = json.loads((folder / "plan.json").read_text())["identity"]
    # The ID baseline changes with the order. Recover each original system's own reference.
    with (folder / "report/metrics.csv").open() as f:
        zero = {(k, s): {} for k, s in product(main.TASKS, seeds)}
        for r in csv.DictReader(f):
            if r["model"] == "swiglu" and r["metric"] == "zero":
                zero[r["task"].removeprefix("motifs_"), int(r["seed"])]["zero_" + r["split"]] = (
                    float(r["value"])
                )
    source, err = {}, {}
    for s in seeds:
        path = OUT / name / (str(s) if len(seeds) > 1 else "")
        rows, pairs = loader(path, s, study_id, zero)
        source.update(rows)
        err.update(pairs)
    return aggregate(original, source, err, methods, seeds, main.METRICS)


def aggregate(original, source, err, methods, seeds, metrics):
    data, summary = {}, []
    for d in ORDERS:
        groups = {p: tuple(k + "_" + d for k in names) for p, names in main.PANELS.items()}
        grid, means = main.pc.panels(source, methods, seeds, groups=groups, metrics=metrics)
        for (p, m, s), row in grid.items():
            if p in main.PAIRS:
                stats = err[p, d, m, s]
                diff = float(stats["difference_mse"])
                floor = original[p, d, "swiglu", s]["floor"]
                require(
                    math.isclose(row["probe"], float(stats["rms"]), abs_tol=1e-13)
                    and floor == float(stats["half_rms"])
                    and math.isclose(
                        row["probe"] ** 2, diff + float(stats["center_mse"]), abs_tol=1e-13
                    )
                    and (stats["blind"] == "False" or math.isclose(math.sqrt(diff), floor)),
                    "Mismatched decomposition",
                )
                row.update(difference=math.sqrt(diff), floor=floor, excess=float(stats["excess"]))
            data[p, d, m, s] = row
        for row in means:
            if row["panel"] in main.PAIRS:
                for k in ("difference", "floor", "excess"):
                    row[k] = fmean(data[row["panel"], d, row["model"], s][k] for s in seeds)
            summary.append(dict(policy=d) | row)
    return data | original, summary


def extra(data, seeds, models=ALL):
    tests, changes = [], []
    for model in models:
        for label, terms in CHANGES.items():
            start = len(changes)
            for s in seeds:
                entries = [
                    (w, data[p, d, model, s])
                    for p, weights in terms.items()
                    for d, w in zip(ORDERS, weights, strict=True)
                    if w
                ]
                changes.append(
                    dict(
                        model=model,
                        metric=label,
                        seed=s,
                        value=sum(w * r["probe"] for w, r in entries),
                        qualified=all(r["first"] and r["id_ok"] for w, r in entries),
                    )
                )
            g = changes[start:]
            tests.append(
                dict(model=model, metric=label)
                | statistics([r["value"] for r in g], sum(r["qualified"] for r in g))
            )
        for p, d in (("sign", "three"), ("sign", "four"), ("damping", "four")):
            start = len(changes)
            for s in seeds:
                r = data[p, d, model, s]
                changes.append(
                    dict(
                        model=model,
                        metric="floor",
                        panel=p,
                        policy=d,
                        seed=s,
                        value=r["floor"] - r["probe"],
                        candidate=r["probe"],
                        baseline=r["floor"],
                        qualified=r["first"] and r["id_ok"],
                    )
                )
            g = changes[start:]
            tests.append(
                dict(
                    model=model,
                    metric="floor",
                    panel=p,
                    policy=d,
                    candidate=fmean(r["candidate"] for r in g),
                    baseline=fmean(r["baseline"] for r in g),
                )
                | statistics([r["value"] for r in g], sum(r["qualified"] for r in g))
            )
    return tests, changes


def compute(data, seeds=SEEDS):
    roster = list(comparisons())
    require(
        len(set(roster)) == len(roster) == 144
        and set(data) == set(product(main.PANELS, ORDERS, ALL, seeds)),
        "Incomplete panel grid",
    )
    tests, draws = main.compare(data, seeds, roster)
    added, changes = extra(data, seeds)
    require(len(tests) == 2016 and len(added) == 248, "Wrong comparison count")
    decide(tests, added)
    return tests, draws, added, changes


def decide(tests, added):
    holm(tests + added)
    main.decisions(tests)
    for r in added:
        if r["metric"] == "floor":
            r["direction"] = direction(r)
        else:
            sign = direction({"change_" + k: v for k, v in r.items()}, "change_")
            r["direction"] = sign if abs(r["benefit"]) >= 0.01 else 0


if __name__ == "__main__":
    for src, folder, seeds in (
        ("motifs_pilot", "motifs_recovery", (56991,)),
        (PARENT, NAME, SEEDS),
    ):
        table, means = read(src, folder, seeds)
        write_csv(OUT / folder / "means.csv", means)
    tests, draws, added, changes = compute(table)
    for name, items in (
        ("contrasts", tests),
        ("contrast_seeds", draws),
        ("thresholds", added),
        ("threshold_seeds", changes),
    ):
        write_csv(OUT / NAME / (name + ".csv"), items)
    for k in (*main.MAIN, "difference", *CHANGES, "floor"):
        g = [r for r in tests + added if r["metric"] == k]
        print(
            k,
            len(g),
            sum(r["qualified"] == len(SEEDS) for r in g),
            [sum(r["direction"] == j for r in g) for j in (-1, 0, 1)],
            sum(bool(r.get("both")) for r in g),
        )
