"""Compare causal calibration with revisable ranks on unrevealed sensor changes."""

from bisect import bisect_left
from pathlib import Path

import numpy as np
from scipy.stats import t

from feature import RATE
from harness.storage import require
from interactions import LAWS, score
from ranktree import RankTree
from ranktree.batch import predict
from scripts.bridges import signals
from scripts.compare import write_csv
from scripts.rank_test import LENGTHS, arrival, mid, ranks, terminal
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json

SYSTEMS = (*LAWS, "sine")
SEEDS = range(31701, 31717)
METHODS = (
    "ideal",
    "raw",
    "zero",
    "known",
    "pooled",
    "known_arrival",
    "arrival",
    "window64",
    "window1024",
    "tree",
    "likelihood",
)
G = 1.5


def fields(x):
    u, v = x[:, 0], x[:, 1]
    return np.stack(
        [score(law, u, v) for law in LAWS] + [np.sqrt(2) * np.sin(np.pi * (u + v))], axis=-1
    )


def sample(seed, n, batch=32):
    rng = np.random.default_rng([31700, seed, n])
    flips = rng.random((n, batch))
    sign = signals(flips, RATE).T
    x = rng.uniform(-1, 1, (batch, 2, n))
    toss, priority = rng.random((2, batch, n))
    slope, offset = rng.normal(size=(2, *x.shape))
    prob = (1 + sign[..., None] * np.tanh(G / np.sqrt(n) * fields(x))) / 2
    polarity = np.where(toss[..., None] < prob, 1, -1).astype(np.int8)
    return dict(
        flips=flips,
        sign=sign,
        x=x,
        toss=toss,
        priority=priority,
        slope=slope,
        offset=offset,
        polarity=polarity,
    )


def shift(data, j):
    x = data["x"]
    n = x.shape[-1]
    require(1 <= j <= n, "Bad segment count")
    cuts = np.zeros_like(data["priority"], dtype=bool)
    cuts[:, 0] = True
    loc = np.argsort(data["priority"][:, 1:], axis=1)[:, : j - 1] + 1
    np.put_along_axis(cuts, loc, True, axis=1)
    start = np.maximum.accumulate(np.arange(n) * cuts, axis=1)[:, None]
    a = 1 + 0.35 * np.tanh(np.take_along_axis(data["slope"], start, axis=2))
    b = 1.5 * np.tanh(np.take_along_axis(data["offset"], start, axis=2))
    raw = np.tanh(a * np.arctanh(x) + b)
    return dict(cuts=cuts, raw=raw)


def rolling(x, width):
    out = np.empty_like(x, dtype=np.int16)
    for row, rank in zip(
        x.reshape(-1, x.shape[-1]).tolist(), out.reshape(-1, x.shape[-1]), strict=True
    ):
        window = []
        for i, value in enumerate(row):
            if i > width:
                window.pop(bisect_left(window, row[i - width - 1]))
            index = bisect_left(window, value)
            window.insert(index, value)
            rank[i] = index
    return out


def by_time(x, online):
    a = x.swapaxes(1, 2)
    n = x.shape[-1]
    r = arrival(a, [n])[n] if online else ranks(a, n)
    return r.swapaxes(1, 2)


def reconstruct(data, d):
    x, raw, cuts = data["x"], d["raw"], d["cuts"]
    n = x.shape[-1]
    require(n <= 16384 and n & (n - 1) == 0, "Expected dyadic record")
    pos = np.arange(n)[None, None]
    start = np.maximum.accumulate(pos * cuts[:, None], axis=2)
    stop = np.minimum.accumulate(np.where(cuts[:, None], pos, n)[:, :, ::-1], axis=2)[:, :, ::-1]
    stop = np.concatenate((stop[:, :, 1:], np.full_like(stop[:, :, :1], n)), axis=2)
    width = stop - start
    pooled = by_time(raw, False)
    # Earlier segments precede every item in the current one in this sortable key.
    block = cuts.cumsum(1)[:, None] * n
    order = block + pooled
    known = by_time(order, False) - start
    np.testing.assert_array_equal(known, by_time(block + by_time(x, False), False) - start)
    idx = dict(
        known=known,
        pooled=pooled,
        known_arrival=by_time(order, True) - start,
        arrival=by_time(pooled, True),
        window64=rolling(raw, 64),
        window1024=rolling(raw, 1024),
    )
    sizes = dict(
        known=width,
        pooled=n,
        known_arrival=pos - start + 1,
        arrival=pos + 1,
        window64=np.minimum(65, pos + 1),
        window1024=np.minimum(1025, pos + 1),
    )
    coords = dict(ideal=x, raw=raw, zero=None)
    for m, r in idx.items():
        require(((r >= 0) & (r < sizes[m])).all(), "Invalid rank")
        d[m] = r.astype(np.int16, copy=False)
        coords[m] = mid(r, sizes[m])
    for m in ("tree", "likelihood"):
        d[m] = coords[m] = predict(raw, likelihood=m == "likelihood")
        if n <= 64:
            for row, expected in zip(raw[0], d[m][0], strict=True):
                tree = RankTree(n, likelihood=m == "likelihood")
                np.testing.assert_allclose(
                    [tree.step(v) for v in row], expected, atol=1e-12, rtol=0
                )
    require(tuple(coords) == METHODS, "Bad methods")
    return coords


def compare(data, j, seed):
    d = shift(data, j)
    coords = reconstruct(data, d)
    batch, _, n = data["x"].shape
    inc = np.empty((n, batch, len(SYSTEMS), len(METHODS)))
    for k, x in enumerate(coords.values()):
        inc[..., k] = 0 if x is None else (data["polarity"] * fields(x)).swapaxes(0, 1)
    inc *= G / np.sqrt(n)
    out = d["out"] = terminal(inc, n)
    require(np.isfinite(out).all(), "Invalid forecast")
    ideal = out[:, :, :1]
    err = ((out - ideal) ** 2).mean(0)
    loss = ((out - data["sign"][:, -1, None, None]) ** 2).mean(0)
    rows = []
    for k, (model, x) in enumerate(coords.items()):
        gap = np.mean((x - data["x"]) ** 2) if x is not None else ""
        for i, law in enumerate(SYSTEMS):
            rows.append(
                dict(
                    seed=seed,
                    law=law,
                    n=n,
                    segments=j,
                    method=model,
                    coordinate=gap,
                    error=err[i, k],
                    scaled=err[i, k] * n / (j * np.log(np.e * n / j)),
                    sign_loss=loss[i, k],
                )
            )
    return d, rows


def intervals(rows):
    table = {(r["law"], r["n"], r["segments"], r["method"], r["seed"]): r["error"] for r in rows}
    require(len(table) == len(rows), "Duplicate measurement")
    for law, n, j, m in sorted({k[:-1] for k in table}):
        if m == "likelihood":
            continue
        diff = np.array([table[law, n, j, m, s] - table[law, n, j, "likelihood", s] for s in SEEDS])
        h = t.ppf(0.975, 15) * diff.std(ddof=1) / 4
        yield dict(
            law=law,
            n=n,
            segments=j,
            control=m,
            benefit=diff.mean(),
            low=diff.mean() - h,
            high=diff.mean() + h,
        )


def run():
    raw = ROOT / "results/local/hidden_test/raw"
    raw.mkdir(parents=True)
    rows, files = [], {}

    def save(name, d):
        path = raw / (name + ".npz")
        with path.open("xb") as f:
            np.savez(f, **d)
        files["raw/" + path.name] = file_hash(path)

    for seed in SEEDS:
        for n in LENGTHS:
            data = sample(seed, n)
            save(f"{seed}_{n}", data)
            for j in dict.fromkeys((1, 2, 4, 16, n // 4)):
                d, batch = compare(data, j, seed)
                save(f"{seed}_{n}_{j}", d)
                rows.extend(batch)
                del d
            del data
        print(seed, len(rows), flush=True)
    summary = list(intervals(rows))
    require(len(rows) == 24640 and len(summary) == 1400 and len(files) == 544, "Incomplete panel")
    out = OUT / "hidden_test"
    out.mkdir()
    for name, table in (("scores", rows), ("intervals", summary)):
        path = out / (name + ".csv")
        write_csv(path, table)
        files[path.name] = file_hash(path)
    sources = (
        "notes/hidden_test.md",
        "notes/hidden_changes.md",
        "notes/margins.md",
        "scripts/bridges.py",
        "scripts/rank_test.py",
        "interactions/__init__.py",
        "feature/__init__.py",
        "curved/__init__.py",
        "ranktree/__init__.py",
        "ranktree/batch.py",
    )
    write_json(
        out / "manifest.json",
        dict(
            source=file_hash(Path(__file__)),
            sources={p: file_hash(ROOT / p) for p in sources},
            files=files,
        ),
    )


if __name__ == "__main__":
    run()
