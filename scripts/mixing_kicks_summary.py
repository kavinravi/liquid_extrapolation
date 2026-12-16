"""Pool energy-walk simulations and compare with independent finite Fourier calculations."""

import json
from collections import defaultdict
from math import fsum, log, sqrt

import numpy as np

from harness.storage import require
from scripts import mixing_kicks as k
from scripts.compare import write_csv
from scripts.mixing_active_summary import tables

BASE = k.OUT / k.NAME
REF = k.OUT / "mixing_sensitivity"


def collect(seeds):
    rate, spread = k.constants()
    sample = np.zeros((1, max(k.TIMES) + 1))
    dummy = k.assess(dict(logr=sample, cost=np.zeros((1, len(k.TIMES)))), rate, spread)
    expected = {(r["t"], r["mode"], r["value"]): str(r["limit"]) for r in dummy}
    require(len(expected) == 871, "Unexpected comparison plan")
    totals = defaultdict(list)
    costs = {}
    for seed in seeds:
        folder = BASE / str(seed)
        meta = json.loads((folder / "manifest.json").read_text())
        require(
            (meta["rate"], meta["spread"], meta["count"], meta["seed"])
            == (rate, spread, k.COUNT, seed),
            "Changed replication",
        )
        streams = set(range(100 * seed, 100 * seed + k.COUNT // k.BATCH))
        seen = set()
        for r in tables(folder, meta, "scores"):
            m, stream = int(r["t"]), int(r["stream"])
            key = m, r["mode"], float(r["value"])
            identity = stream, key
            x, y, z = (float(r[name]) for name in ("total", "squares", "variation"))
            require(
                stream in streams
                and int(r["seed"]) == seed
                and identity not in seen
                and expected[key] == r["limit"]
                and int(r["count"]) == k.BATCH
                and x * x / k.BATCH - 1e-9 <= y <= x + 1e-9 <= k.BATCH + 1e-9
                and 0 <= z <= k.BATCH * m * k.paths.tv(k.CUTOFF + 1)
                and z == costs.setdefault((stream, m), z),
                "Corrupt walk estimate",
            )
            seen.add(identity)
            totals[key].append((x, y))
        require(len(seen) == len(streams) * len(expected), "Incomplete score grid")
    return expected, totals, costs


def summarize(seeds=k.SEEDS):
    expected, totals, costs = collect(seeds)
    n = len(seeds) * k.COUNT
    allowance = sqrt(log(2 * (len(expected) + len(k.TIMES)) / 0.05) / (2 * n))
    refmeta = json.loads((REF / "manifest.json").read_text())
    reference = {
        (int(r["t"]), float(r["budget"])): (float(r["noise_floor"]), float(r["noise_ceiling"]))
        for r in tables(REF, refmeta, "bounds")
    }
    max_half = k.paths.next_fast_len(6 * k.CUTOFF + 64, real=True)
    error = 2 * (np.e / 4) ** 140 / (1 - (np.e / 4) ** 2) + (max_half + 1) * 2 ** (-53)
    costs_by_time = {m: fsum(v for (_, j), v in costs.items() if j == m) / n for m in k.TIMES}
    for key, limit in expected.items():
        m, mode, value = key
        total, square = (fsum(a) for a in zip(*totals[key], strict=True))
        mean = total / n
        se = sqrt(max(0.0, square - total * mean) / (n * (n - 1)))
        bias = costs_by_time[m] + allowance * m * k.paths.tv(k.CUTOFF + 1) + m * error
        lo = max(0.0, mean - allowance - bias)
        hi = min(1.0, mean + allowance + bias)
        row = dict(
            t=m,
            mode=mode,
            value=value,
            n=n,
            risk=mean,
            se=se,
            variation=costs_by_time[m],
            bias=bias,
            allowance=allowance,
            low=lo,
            high=hi,
        )
        if mode == "reference":
            floor, ceil = reference[m, value]
            row.update(
                reference_low=floor, reference_high=ceil, overlap=int(lo <= ceil and hi >= floor)
            )
        else:
            row.update(limit=float(limit), delta=mean - float(limit))
        yield row


if __name__ == "__main__":
    rows = list(summarize())
    write_csv(BASE / "means.csv", rows)
    checks = [r["overlap"] for r in rows if "overlap" in r]
    print(len(rows), len(checks), sum(checks), max(r["bias"] for r in rows))
