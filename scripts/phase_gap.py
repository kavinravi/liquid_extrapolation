"""Restore full coverage for the very same pair of previously unobserved bumps."""

import csv
import json
import math

import numpy as np
from scipy.special import ndtr

from harness.storage import require
from scripts.compare import write_csv
from scripts.phase_precision import B, N, TIMES, design, estimate, horizon, laws
from scripts.precision_summary import DATA, summarize
from scripts.sweep_audit import check
from src.pilot import ROOT
from study.run import file_hash, write_json

SD = 0.03
TASKS = ("plus", "minus")


def evaluate(seed, n, prior, raw):
    tag = f"n{n}_s30_"
    energy = prior["energy"]
    x, idx = design(n, SD, False)
    p = x[idx]
    f = laws(seed, n, len(x))
    noise = SD * np.random.default_rng([19021115, seed, n]).standard_normal(n)
    for law in TASKS:

        def mean(loc):
            return np.sqrt(loc) * (1 - np.cos(f[law](loc)))

        old, y, endpoint, end = prior[tag + law + "_dataset"]
        np.testing.assert_array_equal(y, mean(old) + noise)
        np.testing.assert_array_equal(endpoint, np.full(n, B))
        np.testing.assert_array_equal(end, mean(np.array([B]))[0] + noise)
        new = mean(p) + noise
        fitted, nodes = estimate(x, idx, new, end, energy)
        truth = prior[tag + law + "_rates"][0]
        np.testing.assert_array_equal(truth, f[law](energy))
        pred = fitted[0]
        errors, t = horizon(energy, truth, pred)
        require(np.isfinite(t[0]) and np.any(p != old), "Invalid grid")
        raw[tag + law + "_data"] = np.stack([p, new])
        raw[tag + law + "_node"] = np.stack([x, nodes])
        raw[tag + law + "_rates"] = np.stack([truth, pred])
        raw[tag + law + "_mse"] = errors[0]
        yield dict(
            seed=seed,
            law=law,
            n=n,
            horizon=t[0],
            **{f"mse_{k}": v for k, v in zip(TIMES, errors[0].mean(-1), strict=True)},
        )


def oracle():
    f = laws(15401, 8, 8)
    p = np.array([0.5])
    u, v = [float((np.sqrt(p) * (1 - np.cos(f[k](p))))[0]) for k in TASKS]
    return [
        dict(
            readings=j,
            first_mean=u,
            second_mean=v,
            error=ndtr(-math.sqrt(j) * abs(u - v) / (2 * SD)),
        )
        for j in (0, 1, 2, 4, 8, 16, 32)
    ]


def run():
    meta = json.loads((DATA / "manifest.json").read_text())
    check(DATA / "scores.csv", meta["files"]["scores.csv"])
    with (DATA / "scores.csv").open() as f:
        previous = {
            (int(r["seed"]), int(r["n"]), r["law"]): float(r["horizon"])
            for r in csv.DictReader(f)
            if r["law"] in TASKS and r["method"] == "linear_spline" and float(r["sigma"]) == SD
        }
    root = ROOT / "results/local"
    loc = root / "phase_gap/raw"
    dest = DATA.parent / "phase_gap"
    loc.mkdir(parents=True, exist_ok=False)
    rows, files = [], {}
    for seed in range(15401, 15433):
        key = f"raw/{seed}.npz"
        old = root / DATA.name / key
        check(old, meta["files"][key])
        raw = {}
        with np.load(old) as original:
            for n in N:
                for r in evaluate(seed, int(n), original, raw):
                    prior = previous.pop((seed, n, r["law"]))
                    rows.append(r | dict(before=prior, delta=r["horizon"] - prior))
        path = loc / f"{seed}.npz"
        with path.open("xb") as f:
            np.savez_compressed(f, **raw)
        files[key] = file_hash(path)
    require(not previous, "Missing pairs")
    summaries = []
    draws = np.random.default_rng(981712).integers(32, size=(4096, 32))
    for law in TASKS:
        a = [r for r in rows if r["law"] == law]
        bands, _ = summarize(np.array([r["horizon"] for r in a]).reshape(32, -1), draws)
        gain = np.array([r["delta"] for r in a]).reshape(32, -1)
        lo, hi = np.quantile(np.median(gain[draws], axis=1), [0.025, 0.975], axis=0)
        for j, n in enumerate(N):
            summaries.append(
                dict(
                    law=law + "_full",
                    method="linear_spline",
                    sigma=SD,
                    n=n,
                    median=bands[0][j],
                    low=bands[1][j],
                    high=bands[2][j],
                    change=np.median(gain[:, j]),
                    change_low=lo[j],
                    change_high=hi[j],
                )
            )
    dest.mkdir()
    for name, data in (("scores", rows), ("horizons", summaries), ("intervention", oracle())):
        path = dest / (name + ".csv")
        write_csv(path, data)
        files[path.name] = file_hash(path)
    src = [
        "scripts/phase_precision.py",
        "scripts/precision_summary.py",
        "scripts/phase_gap.py",
        "notes/phase_gap.md",
        str((DATA / "manifest.json").relative_to(ROOT)),
    ]
    write_json(
        dest / "manifest.json", dict(files=files, sources={p: file_hash(ROOT / p) for p in src})
    )
    print(len(rows), "paired curves")


if __name__ == "__main__":
    run()
