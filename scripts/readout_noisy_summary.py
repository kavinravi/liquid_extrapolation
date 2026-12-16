"""Verify the noisy scalar experiment and compute the 64 fixed-budget comparisons."""

import csv
import json
import math
from itertools import product
from statistics import fmean

from scipy.special import ndtr

from harness.storage import require
from scripts.compare import holm, write_csv
from scripts.orbit_contrasts import statistics
from scripts.readout_noisy import BINARY, REAL, RHO, SIZE, designs
from scripts.readout_noisy_replication import NAME, SEEDS
from scripts.sweep_summary import OUT
from study.run import file_hash

CASES = tuple((rho, b, m) for rho in RHO for b, m in designs())
CLEAN = CASES[0]


def key(row):
    mode = row["binary"]
    require(mode in ("True", "False"), "Unknown speed class")
    rho, b, m = float(row["rho"]), float(row["duration"]), int(row["count"])
    require(SIZE * rho**2 + m * b * b == float(row["information"]), "Wrong information scale")
    return mode == "True", (rho, b, m)


def load(folder, seed):
    manifest = json.loads((folder / "manifest.json").read_text())
    require(
        manifest["seed"] == seed
        and tuple(manifest["binary"]) == BINARY
        and tuple(manifest["continuous"]) == REAL,
        "Changed hypotheses",
    )

    def rows(name):
        path = folder / name
        require(file_hash(path) == manifest["files"][name], "Score hash mismatch")
        with path.open() as file:
            for r in csv.DictReader(file):
                require(int(r["seed"]) == seed, "Different draw")
                yield r

    info, results = {}, {}
    for r in rows("pairs.csv"):
        k = key(r)
        kl, p, gap = map(float, (r["kl"], r["sign_risk"], r["gap"]))
        require(
            k not in info
            and 0 <= kl < math.inf
            and 0 < gap < math.inf
            and math.isclose(p, ndtr(-math.sqrt(kl / 2)), rel_tol=2e-12, abs_tol=1e-300)
            and (kl == 0) == (k[1] == CLEAN),
            "Invalid binary diagnostic",
        )
        info[k] = dict(kl=kl, sign_risk=p, gap=gap)
    require(set(info) == set(product((True, False), CASES)), "Incomplete designs")
    for r in rows("scores.csv"):
        binary, design = key(r)
        sign, model = int(r["sign"]), r["model"]
        d, z = float(r["d"]), float(r["reported"])
        u, v, w = float(r["speed"]), float(r["wrong"]), float(r["mse"])
        k = (binary, design, model, sign)
        require(
            k not in results
            and (0.9 <= sign * d <= 1.1)
            and (not binary or d == sign)
            and -1.1 <= z <= 1.1
            and u == (z - d) ** 2
            and v == (0.5 if z == 0 else float(z * d < 0))
            and 0 <= w <= float(r["peak"]) < math.inf,
            "Invalid score",
        )
        results[k] = dict(speed=u, wrong=v, mse=w)
    data = {}
    for (binary, design), row in info.items():
        for model in BINARY if binary else REAL:
            a, b = [results.pop((binary, design, model, j)) for j in (-1, 1)]
            data[binary, design, model] = row | {k: (a[k] + b[k]) / 2 for k in a}
        if design == CLEAN and binary:
            bayes = data[binary, design, "bayes"]
            require(
                bayes["wrong"] == 0.5 and math.isclose(bayes["mse"], row["gap"], rel_tol=1e-12),
                "Failure of the no-information control",
            )
    require(not results, "Extra score")
    return data


def contrasts():
    a, b, c = (0.0, 0.5, 4), (0.0, 0.125, 64), (0.0, 0.03125, 1024)
    for binary in (True, False):
        for other in ("moment", "oracle"):
            yield binary, "profile", None, other, None
        if binary:
            for other in ("profile", "half", "bayes"):
                yield binary, "soft", None, other, None
        else:
            yield binary, "profile", None, "rounded", None
        for u, v in (
            (a, CLEAN),
            (b, CLEAN),
            (c, CLEAN),
            (b, a),
            (c, a),
            (c, b),
            ((0.0, 0.5, 64), a),
            ((0.0, 0.5, 1024), (0.0, 0.5, 64)),
        ):
            yield binary, "profile", u, "profile", v
        for rho in RHO[1:]:
            yield binary, "profile", (rho, 0.0, 0), "profile", CLEAN


def decision(row):
    if row["p_holm"] > 0.05 or abs(row["benefit"]) < 0.1 * max(row["candidate"], row["baseline"]):
        return 0
    positive = row["wins"] > row["n"] / 2 and row["low"] > 0
    negative = row["n"] - row["wins"] - row["ties"] > row["n"] / 2 and row["high"] < 0
    return int(positive) - int(negative)


def compare(data, seeds):
    require(tuple(data) == tuple(seeds), "Missing draw")
    tests, draws = [], []
    for binary, m, u, c, v in contrasts():

        def scores(seed, model, d, metric):
            return fmean(
                data[seed][binary, k, model][metric] for k in (CASES if d is None else [d])
            )

        for metric in ("mse", "speed"):
            tag = dict(
                binary=binary,
                model=m,
                design="all" if u is None else str(u),
                control=c,
                control_design="all" if v is None else str(v),
                metric=metric,
            )
            group = []
            for seed in seeds:
                a, b = scores(seed, m, u, metric), scores(seed, c, v, metric)
                group.append(tag | dict(seed=seed, candidate=a, baseline=b, benefit=b - a))
            draws.extend(group)
            tests.append(
                tag
                | dict(
                    candidate=fmean(r["candidate"] for r in group),
                    baseline=fmean(r["baseline"] for r in group),
                )
                | statistics([r["benefit"] for r in group], len(seeds))
            )
    require(len(tests) == 64 and len(draws) == 64 * len(seeds), "Wrong comparison count")
    holm(tests)
    for row in tests:
        row["direction"] = decision(row)
    return tests, draws


def summaries(data):
    keys = next(iter(data.values())).keys()
    require(all(d.keys() == keys for d in data.values()), "Unequal panels")
    result = []
    for binary, (rho, b, m), method in keys:
        group = [d[binary, (rho, b, m), method] for d in data.values()]
        result.append(
            dict(
                binary=binary,
                rho=rho,
                duration=b,
                count=m,
                information=SIZE * rho**2 + m * b**2,
                model=method,
                n=len(group),
                **{k: fmean(d[k] for d in group) for k in group[0]},
            )
        )
    return result


if __name__ == "__main__":
    folder = OUT / NAME
    data = {s: load(folder / str(s), s) for s in SEEDS}
    tests, draws = compare(data, SEEDS)
    write_csv(folder / "means.csv", summaries(data))
    write_csv(folder / "contrasts.csv", tests)
    write_csv(folder / "contrast_seeds.csv", draws)
    print(len(draws), len(tests), [sum(r["direction"] == a for r in tests) for a in (-1, 0, 1)])
