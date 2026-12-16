"""Finite regression and deployment error at frequencies on both sides of a solver resonance."""

import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from harness.storage import require
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json

NAME = "solver_rates"
SPREADS = (0.25, 0.5, 0.75, 1.0)
BUDGETS = tuple(12 * 2**i for i in range(10))
PROBES = (0.5, 0.75)


def multiples(k):
    waves = {1, k // 4, k, k + 1, 4 * k // 3, 2 * k + 1}
    waves.update(round(k * (1 + 2 / (1 + a)) / 2) for a in SPREADS[:-1])
    if k <= 192:
        waves.update(range(1, 3 * k + 1))
    return sorted(waves)


@lru_cache
def rule(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return (x + 1) / 2, w / 2


def grid(start, end, j, order=16):
    x, w = rule(order)
    count = math.ceil(j * (end - start) * 16 / order)
    h = start + (end - start) * (np.arange(count)[:, None] + x) / count
    return h.ravel(), np.tile(w, count) / count


def wave(k, j, h):
    """Exact displacement and K-stage explicit midpoint, including whole turns."""
    p = j * np.asarray(h, dtype=float)
    true = np.expm1(2j * np.pi * (p - np.rint(p)))
    n = np.rint(p / k)
    z = p - k * n
    approx = (2j * np.pi * p) * (-1.0) ** n * np.exp(1j * np.pi * z) * np.sinc(z) / np.sinc(z / k)
    return true, np.where((true == 0) & (z != 0), 0.0, approx)


def defect(k, j, t, order=16):
    r, w = grid(0, 3 - t, j, order)
    phase, first = wave(k, j, t)
    diff = wave(k, j, r + t)[1] - first - (1 + phase) * wave(k, j, r)[1]
    return (3 - t) * (w @ abs(diff) ** 2)


def moments(k, j, a, order=16):
    h, w = grid(1, 1 + a, j, order)
    true, approx = wave(k, j, h)
    anchor = wave(k, j, 1.0)[1]
    y = np.append(true, 0.0)
    x = np.append(approx, anchor)
    w = 0.5 * np.append(w, 1.0)
    return y, x, w, float(w @ (x.conj() * y).real), float(w @ abs(x) ** 2)


def scores(k, j, order=16):
    h, w = grid(0, 1, j, order)
    true, approx = wave(k, j, h)
    target, pred = wave(k, j, PROBES)
    c, d = (defect(k, j, t, order) for t in PROBES)
    for a in SPREADS:
        y, x, weight, N, D = moments(k, j, a, order)
        b = N / D
        require(D > 0 and abs(b) <= 1 + 1e-12, "Invalid regression moment")
        for name, coef, exact in (
            ("midpoint", b, False),
            ("adaptive", b, True),
            ("defect", N / (D + c + d), False),
            ("cutoff", b if j <= k // 8 else 0.0, False),
            ("averaged", 1.0, True),
        ):
            loss = abs(coef * (true if exact else approx) - true) ** 2
            probe = abs(coef * (target if exact else pred) - target) ** 2
            seen = abs(coef * (y if exact else x) - y) ** 2
            scale = float(j) ** -4
            yield dict(
                steps=k,
                wave=j,
                spread=a,
                method=name,
                cross=N,
                power=D,
                defect_half=c,
                defect_quarters=d,
                coef=coef,
                id_mse=scale * (weight @ seen),
                mean_mse=scale * (w @ loss),
                half_mse=scale * probe[0],
                quarters_mse=scale * probe[1],
                velocity_mse=(2 * np.pi * j * (coef - 1)) ** 2 * scale,
            )


def calculate():
    records = []
    for k in BUDGETS:
        for j in multiples(k):
            records.extend(scores(k, j))
        print(k, len(records), flush=True)
    maxima = {}
    for r in records:
        for metric in ("mean_mse", "half_mse", "quarters_mse", "velocity_mse", "id_mse"):
            key = r["steps"], r["spread"], r["method"], metric
            require(0 <= r[metric] < math.inf, "Invalid score")
            if key not in maxima or r[metric] > maxima[key]["error"]:
                maxima[key] = dict(
                    steps=key[0],
                    spread=key[1],
                    method=key[2],
                    metric=metric,
                    wave=r["wave"],
                    error=r[metric],
                )
    return records, list(maxima.values())


def run():
    out = OUT / NAME
    records, peaks = calculate()
    out.mkdir()
    tables = {"scores.csv": records, "maxima.csv": peaks}
    for name, table in tables.items():
        write_csv(out / name, table)
    paths = [Path(__file__), ROOT / "scripts/compare.py", ROOT / "notes/solver_rates.md"]
    write_json(
        out / "manifest.json",
        dict(
            sources={str(p.relative_to(ROOT)): file_hash(p) for p in paths},
            files={k: file_hash(out / k) for k in tables},
        ),
    )


if __name__ == "__main__":
    run()
