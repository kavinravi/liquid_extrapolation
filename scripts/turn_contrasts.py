"""Signed Short comparisons, with four indistinguishable-world controls per draw."""

import csv
import json
import math
import re
from collections import defaultdict
from itertools import product
from statistics import fmean

import turns
from harness.storage import require
from scripts import orbit_contrasts as oc
from scripts.compare import write_csv
from scripts.exposure_contrasts import rows
from scripts.sweep_summary import OUT, index, open_metrics
from study.run import file_hash

NAME = "turn_replication"
SEEDS = tuple(range(47001, 47025))
LARGE = (
    "swiglu",
    "gru",
    "liquid",
    "cfc",
    "affine",
    "delta",
    "spiral",
    "standalone",
    "axis_static",
    "axis_phase",
    "axis_rate",
    "axis",
)
SMALL = ("linear", "phase", "rate", "both", "initial", "local", "low", "high")
MODELS = LARGE + SMALL + ("regression",)
DESIGNS = [o + "_" + t for o, t in product(turns.ORDERS, turns.SCHEDULES)]


def pairs():
    for m in LARGE:
        if m != "axis":
            yield "axis", m
    for m, c in (("liquid", "swiglu"), ("liquid", "gru"), ("cfc", "gru")):
        yield m, c
    for prefix, static in (("axis_", "axis_static"), ("", "linear")):
        phase, rate = prefix + "phase", prefix + "rate"
        yield phase, static
        yield rate, static
        yield phase, rate
    for m in (*SMALL, "regression", "axis", "swiglu", "gru", "liquid", "cfc"):
        if m != "both":
            yield "both", m
    for m in ("local", "linear", "axis", "liquid", "gru"):
        yield "regression", m


def comparisons():
    choices = tuple(pairs())
    require(len(choices) == len(set(map(frozenset, choices))) == 38, "Wrong method pairs")
    for law, d, (m, c) in product(turns.FAMILIES, DESIGNS, choices):
        yield law, d, m, d, c
    hg, hs, sg, ss = DESIGNS
    for law, m, (d, e) in product(
        turns.FAMILIES, MODELS, ((sg, hg), (ss, hs), (hs, hg), (ss, sg), (ss, hg))
    ):
        yield law, d, m, e, m


def direction(row, prefix=""):
    r = {k.removeprefix(prefix): v for k, v in row.items() if k.startswith(prefix)}
    if not prefix and abs(r["benefit"]) < 0.1 * max(r["candidate"], r["baseline"]):
        return 0
    if oc.passes(r):
        return 1
    rev = r | dict(wins=r["n"] - r["ties"] - r["wins"], benefit=-r["benefit"], low=-r["high"])
    return -int(oc.passes(rev))


def compute(data, seeds=SEEDS):
    require(set(data) == set(product(turns.FAMILIES, DESIGNS, MODELS, seeds)), "Missing draw")
    tests, draws = oc.paired(comparisons(), data, seeds)
    for i, r in enumerate(tests):
        group = draws[i * len(seeds) : (i + 1) * len(seeds)]
        for d in group:
            d["diagnostic_worlds"] = sum(
                data[d["panel"], design, m, d["seed"]].get("diagnostic_worlds", 0)
                for design, m in ((d["design"], d["model"]), (d["control_design"], d["control"]))
            )
            require(not d["diagnostic_worlds"] or not d["id_ok"], "Diagnostic qualified")
        r["diagnostic_draws"] = sum(d["diagnostic_worlds"] > 0 for d in group)
        matched = r["design"] == r["control_design"]
        del r["passes"]
        r["direction"] = direction(r)
        if matched:
            del r["larger"]
            r["excess"] = direction(r, "margin_")
            r["both"] = bool(r["direction"] and r["direction"] == r["excess"])
    require(len(tests) == 771 and sum("excess" in r for r in tests) == 456, "Wrong family")
    return tests, draws


def read(name, seeds):
    folder = OUT / name
    source = OUT / (name + "_scores")
    info = index(folder / "report")
    manifest = json.loads((source / "manifest.json").read_text())
    require(
        info["planned"] == info["complete"] + info["failures_reproduced"] == 960 * len(seeds)
        and info["replayed"] == info["complete"]
        and info["max_abs"] == 0
        and manifest["study"] == info["id"]
        and manifest["replay"] == file_hash(folder / "replay.json")
        and manifest["files"]["scores.csv"] == file_hash(source / "scores.csv"),
        "Changed source",
    )
    trials = dict(rows(folder / "report/trials.csv"))
    for failure in json.loads((folder / "replay.json").read_text()).get("order_failures", []):
        task, s, m = failure["key"].split("/")
        row = trials[task, m, int(s)]
        require(row["status"] == "failed" and row["id_ok"] != "True", "Unexpected diagnostic")
        for split in ("id", "short"):
            row[split] = failure["metrics"][split]["rmse"]
            row["zero_" + split] = failure["metrics"][split]["zero"]
    with open_metrics(folder / "report") as f:
        for r in csv.DictReader(f):
            if r["split"] in ("id", "short") and r["metric"] in ("rmse", "zero"):
                key = r["task"], r["model"], int(r["seed"])
                col = ("" if r["metric"] == "rmse" else "zero_") + r["split"]
                require(col not in trials[key], "Repeated metric")
                trials[key][col] = float(r["value"])
    data = {}
    with (source / "scores.csv").open() as f:
        for r in csv.DictReader(f):
            m, k, law, d, s = (
                r["model"],
                r["split"],
                r["family"],
                r["order"] + "_" + r["timing"],
                int(r["seed"]),
            )
            if m in ("oracle", "local_oracle") or k not in ("id", "short"):
                continue
            world_rows = [
                trials[f"turns_{law}_{w}_{d}", m if m != "regression" else "gru", s]
                for w in turns.WORLDS
            ]
            a = data.setdefault((law, d, m, s), {})
            require(k not in a and 0 <= float(r["rmse"]) < math.inf, "Repeated or invalid endpoint")
            a[k] = float(r["rmse"])
            a["zero_" + k] = math.sqrt(fmean(w["zero_" + k] ** 2 for w in world_rows))
            ok = r["id_passes"] == "4"
            first = r["first"] == "True"
            n = int(r.get("diagnostic_worlds", 0))
            require(
                n == a.setdefault("diagnostic_worlds", n)
                and n
                == (sum(w["status"] == "failed" for w in world_rows) if m != "regression" else 0),
                "Missing diagnostic label",
            )
            require(
                ok == a.setdefault("id_ok", ok) and first == a.setdefault("first", first),
                "ID status",
            )
            if m != "regression":
                require(
                    ok == all(w["id_ok"] == "True" for w in world_rows)
                    and first == all(w["attempt"] == "1" for w in world_rows)
                    and math.isclose(
                        a[k] ** 2, fmean(w[k] ** 2 for w in world_rows), rel_tol=1e-12
                    ),
                    "Wrong pooling",
                )
    require(set(data) == set(product(turns.FAMILIES, DESIGNS, MODELS, seeds)), "Incomplete panel")
    return data


def system_columns(row):
    # The frozen calibration table's 'order' stores the Order split digest.
    prefix, family, world, order, timing = row["task"].split("_")
    require(
        prefix == "turns"
        and family == row["family"]
        and world == row["world"]
        and timing == row["timing"]
        and order in turns.ORDERS
        and all(re.fullmatch("[0-9a-f]{64}", row[k]) for k in turns.SPLITS),
        "Invalid system label or data key",
    )
    return row | {"data_order": row["order"], "order": order}


def summarize(name, seeds):
    source = OUT / (name + "_scores")
    hashes = json.loads((source / "manifest.json").read_text())["files"]
    for k in ("scores.csv", "systems.csv"):
        require(file_hash(source / k) == hashes[k], "Changed calibration")
    with (source / "systems.csv").open() as f:
        systems = [system_columns(r) for r in csv.DictReader(f)]
    expected = set(product(seeds, turns.FAMILIES, turns.WORLDS, turns.ORDERS, turns.SCHEDULES))
    for r in systems:
        expected.remove((int(r["seed"]), r["family"], r["world"], r["order"], r["timing"]))
    require(not expected, "Missing calibration")
    write_csv(source / "labeled_systems.csv", systems)
    grouped = defaultdict(list)
    fields = ("family", "order", "timing", "split", "model")
    with (source / "scores.csv").open() as f:
        for r in csv.DictReader(f):
            grouped[tuple(r[k] for k in fields)].append(r)
    require(len(grouped) == 12 * 9 * 23, "Missing panels")
    means = []
    for key, series in grouped.items():
        require(sorted(int(r["seed"]) for r in series) == list(seeds), "Incomplete draws")
        means.append(
            dict(zip(fields, key, strict=True))
            | dict(
                n=len(series),
                qualified=sum(r["id_passes"] == "4" and r["first"] == "True" for r in series),
                diagnostic_worlds=sum(int(r.get("diagnostic_worlds", 0)) for r in series),
                **{
                    k: fmean(float(r[k]) for r in series)
                    for k in (
                        "rmse",
                        "final_rmse",
                        "excess",
                        "floor",
                        "sign",
                        "winding",
                        "interaction",
                    )
                },
                mse=fmean(float(r["rmse"]) ** 2 for r in series),
            )
        )
    write_csv(source / "means.csv", means)


if __name__ == "__main__":
    tests, draws = compute(read(NAME, SEEDS))
    summarize("turn_pilot", (46991,))
    summarize(NAME, SEEDS)
    write_csv(OUT / NAME / "contrasts.csv", tests)
    write_csv(OUT / NAME / "contrast_seeds.csv", draws)
    print(
        len(tests),
        len(draws),
        sum(r["qualified"] == 24 for r in tests),
        [sum(r["direction"] == d for r in tests) for d in (-1, 0, 1)],
        sum(bool(r.get("both")) for r in tests),
    )
