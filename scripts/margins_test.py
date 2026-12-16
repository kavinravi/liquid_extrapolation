"""Couple one-channel rank filters across polarity biases at constant gain magnitude."""

from pathlib import Path

import numpy as np
from scipy.stats import t

from feature import RATE
from harness.storage import require
from scripts.bridges import signals
from scripts.compare import write_csv
from scripts.rank_test import LENGTHS, mid, ranks, terminal
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json

BIAS = (0, 1 / 64, 1 / 16, 1 / 4, 1 / 2, 1)
SEEDS = range(31501, 31517)


def compare(seed, n, batch=128):
    rng = np.random.default_rng([31500, seed, n])
    shape = n, batch
    flips, mag, toss, key = rng.random((4, *shape))
    shift = rng.normal(size=shape)
    sign = signals(flips, RATE)
    gain = 1.5 * np.sqrt(3 / n)
    y = np.where(toss < (1 + sign * np.tanh(gain * mag)) / 2, mag, -mag)
    target = terminal(gain * y, n)
    data = dict(
        flips=flips, mag=mag, toss=toss, key=key, shift=shift, sign=sign, y=y, target=target
    )
    widths = tuple(dict.fromkeys((n, n // 4, n // 16, 4, 1)))
    rows = []
    for k, b in enumerate(BIAS):
        s = np.where(key < (1 + b) / 2, 1, -1).astype(np.int8)
        x = s * y
        np.testing.assert_array_equal(x * s, y)
        data[f"s{k}"], data[f"x{k}"] = s, x
        values = np.empty((*shape, len(widths)))
        for j, m in enumerate(widths):
            transformed = np.tanh(np.arctanh(x) + np.repeat(shift[::m], m, axis=0))
            rank = ranks(transformed, m)
            np.testing.assert_array_equal(rank, ranks(x, m))
            data[f"rank{k}_{m}"] = rank
            values[..., j] = gain * s * mid(rank, m)
        out = terminal(values, n)
        require(np.isfinite(out).all(), "Invalid posterior")
        for m, pred in zip(widths, out.T, strict=True):
            data[f"out{k}_{m}"] = pred
            risk = np.mean((pred - target) ** 2)
            rows.append(
                dict(
                    seed=seed,
                    n=n,
                    segments=n // m,
                    width=m,
                    bias=b,
                    error=risk,
                    scaled=risk / (1 / m + b * b),
                    sign_loss=np.mean((pred - sign[-1]) ** 2),
                    ideal_loss=np.mean((target - sign[-1]) ** 2),
                    zero=np.mean(target**2),
                )
            )
    return data, rows


def intervals(rows):
    table = {(r["n"], r["width"], r["bias"], r["seed"]): r["error"] for r in rows}
    require(len(table) == len(rows), "Duplicate measurements")

    def values(n, m, b):
        return np.array([table[n, m, b, s] for s in SEEDS])

    for n, m, b in sorted({k[:3] for k in table}):
        x = values(n, m, b)
        parts = dict(error=x, scaled=x / (1 / m + b * b))
        if b:
            parts["excess"] = x - values(n, m, 0)
        if n == 16384:
            before = m if m <= 4 else m // 64
            parts["slope_width" if m <= 4 else "slope_count"] = np.log(
                values(256, before, b) / x
            ) / np.log(64)
        for metric, y in parts.items():
            h = t.ppf(0.975, 15) * y.std(ddof=1) / 4
            yield dict(
                n=n,
                segments=n // m,
                width=m,
                bias=b,
                metric=metric,
                mean=y.mean(),
                low=y.mean() - h,
                high=y.mean() + h,
            )


def run():
    raw = ROOT / "results/local/margins_test/raw"
    raw.mkdir(parents=True)
    rows, files = [], {}
    for seed in SEEDS:
        for n in LENGTHS:
            data, batch = compare(seed, n)
            path = raw / f"{seed}_{n}.npz"
            with path.open("xb") as f:
                np.savez(f, **data)
            files["raw/" + path.name] = file_hash(path)
            rows.extend(batch)
            del data
        print(seed, len(rows), flush=True)
    summary = list(intervals(rows))
    require(len(rows) == 2592 and len(summary) == 489 and len(files) == 96, "Incomplete grid")
    out = OUT / "margins_test"
    out.mkdir()
    for name, table in (("scores", rows), ("intervals", summary)):
        path = out / (name + ".csv")
        write_csv(path, table)
        files[path.name] = file_hash(path)
    sources = (
        "notes/margins.md",
        "notes/margins_test.md",
        "scripts/rank_test.py",
        "scripts/bridges.py",
        "feature/__init__.py",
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
