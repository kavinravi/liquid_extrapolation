"""Test rank-based filtering under unknown piecewise monotone sensor changes."""

from pathlib import Path

import numpy as np
from scipy.stats import t

from curved import score
from feature import GAINS, RATE
from harness.storage import require
from scripts.bridges import signals
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json

LAWS = ("wave", "poly")
LENGTHS = (16, 64, 256, 1024, 4096, 16384)
METHODS = ("known", "raw", "pooled", "segment", "arrival", "zero")


def interaction(law, u, v):
    if law == "wave":
        return np.sqrt(6) * u * np.sin(np.pi * v)
    return score(law, u, v)


def sample(law, seed, n, batch=128):
    rng = np.random.default_rng([29500, seed, n, LAWS.index(law)])
    shape = (n, batch)
    keys = rng.integers(4, size=shape).astype(np.int8)
    flips = rng.random(shape)
    sign = signals(flips, RATE)
    z = rng.random((3, *shape))
    u, v, toss = z[0], 2 * z[1] - 1, z[2]
    a = np.asarray(GAINS)[keys] / np.sqrt(n)
    u = np.where(toss < 0.5 + 0.5 * sign * np.tanh(a * interaction(law, u, v)), u, -u)
    shift = rng.normal(size=(2, *shape))
    return dict(keys=keys, flips=flips, sign=sign, z=z, shift=shift, x=np.stack((u, v)))


def ranks(x, width):
    """Zero-based ranks. Rows along the penultimate axis are consecutive readings."""
    n = x.shape[-2]
    require(n % width == 0 and width <= 32767, "Bad segment width")
    y = x.swapaxes(-1, -2).reshape(-1, width)
    order = np.argsort(y, axis=1)
    require((np.diff(np.take_along_axis(y, order, 1), axis=1) > 0).all(), "Tied readings")
    rank = np.empty(y.shape, dtype=np.int16)
    np.put_along_axis(rank, order, np.arange(width, dtype=np.int16)[None, :], axis=1)
    return rank.reshape(x.swapaxes(-1, -2).shape).swapaxes(-1, -2)


def mid(rank, m):
    return (2.0 * rank + 1) / m - 1


def arrival(x, widths):
    """Count preceding smaller values. Stable partition in time halves preserves value order."""
    n = x.shape[-2]
    require(
        n <= 32767 and n & (n - 1) == 0 and set(widths) <= {1 << j for j in range(n.bit_length())},
        "Expected dyadic windows",
    )
    y = x.swapaxes(-1, -2).reshape(-1, n)
    order = (np.argsort(y, axis=1) + np.arange(0, y.size, n)[:, None]).ravel()
    earlier = np.zeros(order.size, dtype=np.int16)
    snapshots = {}
    w = n
    while w > 1:
        if w in widths:
            snapshots[w] = earlier.copy()
        left = (order & (w // 2)) == 0
        number = left.reshape(-1, w).cumsum(1, dtype=np.int16).ravel()
        earlier[order[~left]] += number[~left]
        order = np.stack(
            (order[left].reshape(-1, w // 2), order[~left].reshape(-1, w // 2)), axis=1
        ).ravel()
        w //= 2
    snapshots[1] = earlier
    return {
        m: (earlier - snapshots[m]).reshape(x.swapaxes(-1, -2).shape).swapaxes(-1, -2)
        for m in widths
    }


def terminal(increments, n):
    a = np.exp(-RATE / n)
    state = np.zeros(increments.shape[1:])
    for step in increments:
        state = np.tanh(step + np.arctanh(a * state))
    return state


def compare(law, seed, n, batch=128):
    data = sample(law, seed, n, batch)
    x = data["x"]
    widths = tuple(dict.fromkeys((n, n // 4, n // 16, 4, 1)))
    seen = arrival(x, widths)
    gains = np.asarray(GAINS)[data["keys"]] / np.sqrt(n)
    rows = []
    for m in widths:
        label = f"m{m}_"
        shifted = np.tanh(np.arctanh(x) + np.repeat(data["shift"][:, ::m], m, axis=1))
        within = ranks(shifted, m)
        np.testing.assert_array_equal(within, ranks(x, m))
        pooled = ranks(shifted, n)
        online = seen[m]
        data.update(
            {
                label + k: v
                for k, v in dict(
                    shifted=shifted, within=within, pooled=pooled, arrival=online
                ).items()
            }
        )
        values = np.stack(
            [
                gains * interaction(law, *v)
                for v in (
                    x,
                    shifted,
                    mid(pooled, n),
                    mid(within, m),
                    mid(online, (np.arange(n) % m + 1)[:, None]),
                )
            ],
            axis=-1,
        )
        output = np.column_stack((terminal(values, n), np.zeros(batch)))
        require(np.isfinite(output).all(), "Nonfinite answer")
        data[label + "out"] = output
        if n <= 256:
            t = n // 2 + 1
            available = shifted[:, :t, :16]
            # Complete earlier segments stay fixed. Recompute the partial last segment.
            cut = t - (t - 1) % m - 1
            local = mid(within[:, :t, :16], m)
            local[:, cut:] = mid(ranks(available[:, cut:], t - cut), t - cut)
            inc = gains[:t, :16] * interaction(law, *local)
            query = np.stack((values[:t, :16, 0], inc, values[:t, :16, 3]), axis=-1)
            data[label + "prefix"] = terminal(query, n)
        for j, method in enumerate(METHODS):
            y = output[:, j]
            rows.append(
                dict(
                    seed=seed,
                    law=law,
                    n=n,
                    segments=n // m,
                    width=m,
                    method=method,
                    error=np.mean((y - output[:, 0]) ** 2),
                    sign_loss=np.mean((y - data["sign"][-1]) ** 2),
                )
            )
    return data, rows


def intervals(rows):
    table = {(r["law"], r["n"], r["width"], r["method"], r["seed"]): r["error"] for r in rows}
    require(len(table) == len(rows), "Duplicate row")

    def values(law, n, m, method):
        return np.array([table[law, n, m, method, s] for s in range(29501, 29517)])

    def stat(law, n, m, method, measure, x):
        h = t.ppf(0.975, 15) * x.std(ddof=1) / 4
        return dict(
            law=law,
            n=n,
            segments=n // m,
            width=m,
            method=method,
            measure=measure,
            mean=x.mean(),
            low=x.mean() - h,
            high=x.mean() + h,
        )

    for law, n, m in sorted({k[:3] for k in table}):
        ref = values(law, n, m, "segment")
        yield stat(law, n, m, "segment", "scaled", m * ref)
        for method in METHODS:
            if method != "segment":
                yield stat(law, n, m, method, "minus_segment", values(law, n, m, method) - ref)
        if n == 16384:
            before = m if m <= 4 else m // 64
            d = np.log(values(law, 256, before, "segment") / ref) / np.log(64)
            yield stat(
                law, n, m, "segment", "slope_fixed_width" if m <= 4 else "slope_fixed_count", d
            )


def run():
    raw = ROOT / "results/local/rank_test/raw"
    raw.mkdir(parents=True)
    rows, files = [], {}
    for law in LAWS:
        for seed in range(29501, 29517):
            for n in LENGTHS:
                data, batch = compare(law, seed, n)
                path = raw / f"{law}_{seed}_{n}.npz"
                with path.open("xb") as f:
                    np.savez(f, **data)
                files["raw/" + path.name] = file_hash(path)
                rows.extend(batch)
                del data
            print(law, seed, len(rows), flush=True)
    summary = list(intervals(rows))
    require(len(rows) == 5184 and len(summary) == 334 and len(files) == 192, "Incomplete panel")
    out = OUT / "rank_test"
    out.mkdir()
    for name, table in (("scores", rows), ("intervals", summary)):
        path = out / (name + ".csv")
        write_csv(path, table)
        files[path.name] = file_hash(path)
    sources = (
        "notes/ranks.md",
        "notes/rank_test.md",
        "curved/__init__.py",
        "feature/__init__.py",
        "scripts/bridges.py",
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
