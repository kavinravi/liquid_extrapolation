"""Count training qualifications and compare risk on the same noisy systems."""

import csv
import json
import math
from itertools import combinations, product
from statistics import fmean

from harness.storage import require
from mixing import AMPLITUDES, LENGTHS
from scripts import mixing_identification as study, mixing_summary as base
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from study.run import file_hash

METHODS = (*study.METHODS, "native", "gate", "soft", "ensemble")
LENS = tuple(LENGTHS.values())
HORIZONS = (16, 24, 32, 48, 64, 96)


def tables(path, meta, key):
    p = path / (key + ".csv")
    require(file_hash(p) == meta["files"][p.name], "Changed scores")
    with p.open() as f:
        yield from csv.DictReader(f)


def read(name, seeds):
    parent = "mixing_pilot" if name == study.PILOT else "mixing_replication"
    id0 = json.loads((OUT / parent / "plan.json").read_text())["identity"]
    raw, _ = base.read(parent, seeds)
    data, groups = {}, {}
    for seed in seeds:
        path = OUT / name / str(seed)
        meta = json.loads((path / "manifest.json").read_text())
        require(meta["study"] == id0 and meta["seed"] == seed, "Wrong upstream data")
        for row in tables(path, meta, "scores"):
            amp, n = row["panel"], int(row["length"])
            method = row["method"] if row["head"] == "point" else row["head"]
            key = amp, method, seed
            r = data.setdefault(key, dict(first=True))
            v = float(row["mse"])
            freq = float(row["coverage"])
            on, off = float(row["kept_mse"]), float(row["dropped_mse"])
            zero = data.setdefault((amp, "zero", seed), dict(first=True, id_ok=True))
            require(
                int(row["seed"]) == seed
                and 0 <= freq <= 1
                and 0 <= v <= 8.01
                and str(n) not in r
                and math.isclose(float(row["rmse"]) ** 2, v, abs_tol=1e-15)
                and math.isclose(on + off, v, abs_tol=1e-15)
                and zero.setdefault(str(n), float(row["zero"])) == float(row["zero"]),
                "Inconsistent risk",
            )
            r[str(n)] = v
            if n == 4:
                r["id_ok"] = v < 0.25 * zero[str(n)]
            if method == "native":
                split = next(k for k, length in LENGTHS.items() if length == n)
                require(
                    math.isclose(raw[amp, "tied", seed][split] ** 2, v, abs_tol=1e-15)
                    and raw[amp, "tied", seed]["first"],
                    "Tied mismatch",
                )
            groups.setdefault((amp, method, n), []).append((v, freq, on, off, zero[str(n)]))
    require(
        set(data) == set(product(AMPLITUDES, (*METHODS, "zero"), seeds))
        and all(r.keys() == {"first", "id_ok", *map(str, LENS)} for r in data.values()),
        "Missing method",
    )
    summary = []
    for (amp, method, n), group in groups.items():
        value, coverage, on, off, zero = map(fmean, zip(*group, strict=True))
        summary.append(
            dict(
                panel=amp,
                method=method,
                length=n,
                n=len(group),
                qualified=sum(data[amp, method, s]["id_ok"] for s in seeds),
                mse=value,
                zero=zero,
                coverage=coverage,
                accepted=on / coverage if coverage else None,
                rejected=off / (1 - coverage) if coverage < 1 else None,
            )
        )
    return data, summary


def pairs():
    for c in ("moment", "cold", "refined", "projected", "native"):
        yield "warm", c
    yield "projected", "native"
    yield from combinations(("ensemble", "soft", "gate", "warm"), 2)
    for m in ("ensemble", "gate", "warm"):
        yield m, "zero"


def compute(data, seeds=study.SEEDS):
    choices = list(pairs())
    require(len(set(map(frozenset, choices))) == len(choices) == 15, "Wrong comparison list")
    tests, draws = base.compare(data, seeds, AMPLITUDES, choices, tuple(map(str, HORIZONS)), "48")
    require(len(tests) == 180, "Wrong test count")
    base.decide(tests, "48")
    return tests, draws


if __name__ == "__main__":
    for name, seeds in ((study.PILOT, (59091,)), (study.FULL, study.SEEDS)):
        data, summary = read(name, seeds)
        write_csv(OUT / name / "means.csv", summary)
    tests, draws = compute(data)
    write_csv(OUT / name / "contrasts.csv", tests)
    write_csv(OUT / name / "contrast_seeds.csv", draws)
    print(len(tests), sum(bool(r["direction"]) for r in tests))
