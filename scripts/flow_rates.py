"""Worst frequencies and exact finite errors in the duration design calculation."""

from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from harness.storage import require
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json

NAME = "flow_rates"
SOURCES = ("notes/flow_rates.md", "scripts/compare.py")
SIZES = tuple(6 * 2**b for b in range(7, 31))
GOLD = (np.sqrt(5) - 1) / 2


def scale(n, s, m, kind, loss):
    if kind == "population":
        return n ** (m / (2 * (s * m + 1)) if loss == "state" else 1 / (2 * s))
    if loss == "velocity" or m == 3:
        return n ** (1 / (2 * s + 1))
    if m == 1:
        return n ** (1 / (2 * s + 2))
    return brentq(lambda x: x ** (2 * s + 1) * (1 + np.log(x)) - n, 1, n)


def schedules(n, s, kind):
    yield "half", 2, 1
    yield "golden", 0, 1
    yield "quarters", 4, 3
    yield "uniform", 0, 0
    for m in (1, 2, 3):
        for loss in ("state", "velocity"):
            k = scale(n, s, m, kind, loss)
            q = int(np.ceil((2 * k) ** (1 / m)))
            yield f"{loss}_{m}", q, m


def matrix(name, q, m, j):
    if name == "golden":
        h = (GOLD * j)[None, :]
    elif name == "quarters":
        h = (np.arange(1, 4)[:, None] * j % 4) / 4
    else:
        require(m > 0 and q >= 2, "Expected discrete intervals")
        d = q ** np.arange(1, m + 1)[:, None]
        h = (j % d) / d
    return 4 * np.sin(np.pi * h) ** 2


def population(n, s, name, q, m):
    # The first-mode value is at least 1/n for both objectives.
    limit = int(np.ceil(n ** (1 / (2 * s - 2))))
    j = np.arange(1, limit + 1)
    d = matrix(name, q, m, j).mean(0) / 4 if m else np.full_like(j, 0.5, dtype=float)
    a = np.minimum(
        j.astype(float) ** (-2 * s), np.divide(1 / n, d, out=np.full_like(d, np.inf), where=d > 0)
    )
    result = dict(limit=limit)
    for loss, k in (("state", 0), ("velocity", 2)):
        y = a * j**k
        i = y.argmax()
        require(y[i] >= (limit + 1) ** (k - 2 * s), "Unchecked tail")
        result.update({loss: y[i], loss + "_mode": j[i], loss + "_D": d[i]})
    return result


def moments(n, name, q, m, limit):
    j = np.arange(1, limit + 1)
    if not m:
        require(2 * limit < n, "Uniform design aliases within the search")
        return j, np.full(limit, 2.0), 4 + 2 * np.eye(limit)
    b = matrix(name, q, m, j)
    return j, b.mean(0), b.T @ b / m


def curve(n, s, name, q, m):
    limit = min(512, n // 3)
    j, b, c = moments(n, name, q, m, limit)
    # A consecutive cutoff must stop at the first exact null.
    stop = int(np.flatnonzero(b == 0)[0]) if 0 in b else limit - 1
    u = 2 / (n * b[:stop])
    cross = c[:stop].copy()
    cross *= 2
    np.fill_diagonal(cross, c.diagonal()[:stop])
    g = cross / (n * b[:stop, None] ** 2)
    norm = j.astype(float) ** (-2 * s)
    weights = np.array([np.ones(limit), j * j])
    floor = np.zeros(2)
    active = np.zeros_like(weights)
    best = np.full(2, np.inf)
    for cut in range(stop + 1):
        if cut:
            floor += weights[:, cut - 1] * u[cut - 1]
            active += weights[:, cut - 1, None] * g[cut - 1]
            if np.all(floor >= best):
                return
        cost = active.copy()
        cost[:, cut:] += weights[:, cut:]
        cost *= norm
        worst = cost.argmax(1)
        peak = cost.max(1)
        tail = (np.array([1.0, (limit + 1) ** 2]) + 4 * floor) / (limit + 1) ** (2 * s)
        require(np.all(peak >= tail), "Unchecked maximizer beyond computed modes")
        risk = floor + peak
        best = np.minimum(best, risk)
        yield dict(
            cut=cut,
            state=risk[0],
            velocity=risk[1],
            state_mode=worst[0] + 1,
            velocity_mode=worst[1] + 1,
            state_noise=floor[0],
            velocity_noise=floor[1],
        )
    require(b[stop] == 0, "Unchecked larger cutoffs")


def results():
    pop, rows, opt = [], [], []
    for n in SIZES:
        for s in (2, 3):
            for name, q, m in schedules(n, s, "population"):
                pop.append(dict(n=n, s=s, design=name, q=q, m=m, **population(n, s, name, q, m)))
            for name, q, m in schedules(n, s, "labels"):
                info = dict(n=n, s=s, design=name, q=q, m=m)
                block = [info | v for v in curve(n, s, name, q, m)]
                rows.extend(block)
                for metric in ("state", "velocity"):
                    opt.append(min(block, key=lambda r: r[metric]) | dict(objective=metric))
    require(len(pop) == 480 and len(opt) == 960, "Incomplete design comparison")
    return dict(population=pop, curves=rows, optimal=opt)


def run():
    tables = results()
    out = OUT / NAME
    out.mkdir()
    hashes = {}
    for name, rows in tables.items():
        path = out / (name + ".csv")
        write_csv(path, rows)
        hashes[path.name] = file_hash(path)
        print(name, len(rows))
    write_json(
        out / "manifest.json",
        dict(
            source=file_hash(Path(__file__)),
            sources={k: file_hash(ROOT / k) for k in SOURCES},
            files=hashes,
        ),
    )


if __name__ == "__main__":
    run()
