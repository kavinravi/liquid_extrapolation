"""Whole-waveform partitions and prospective windows of Princeton MagNet."""

from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
import re

import numpy as np
from scipy.sparse.csgraph import connected_components

from harness.storage import require
from study.run import file_hash

RELEASE = "b07e355860adaa8ed7ac91c39a5179817836e9e9"
SOURCE = {
    "3C92": ["29357439ba9205596472a14a2ac106a4172a01970d10cc73eef29ef42eaa12cb", 1260],
    "3C95": ["ef3d33c299d0f4b9d540ff1ab06bb68465a6b7fd1f6a823b6ed8733ff59c78f3", 945],
    "FEC007": [
        "295d7886b594161c8a3a2c4a191f18f09b404e00d3ffbd3240e3838d85e90e34",
        1116,
    ],
    "FEC014": [
        "6beab050a1b7eec8fa360b0e3d1284adbb44253c3a4d5872ad0a1be16cda741f",
        1242,
    ],
    "T37": ["439f28d73619c5202d81525b88a5a4fe5186ad245918db83b075d0452a1b0435", 1080],
}
BANDS = ("dense", "fast")
PAST, AHEAD, RATIO = 8, 16, 4
META = 2 * (1 + PAST)
FEATURES = META + 6


def component(b):
    def similarity(x):
        x = x - x.mean(axis=1, keepdims=True)
        size = np.linalg.norm(x, axis=1, keepdims=True)
        require((size > 0).all(), "Constant trace")
        x = x / size
        return abs(x @ x.T)

    x = b.astype(float)
    edges = np.maximum(similarity(x), similarity(np.diff(x, axis=1))) >= 0.97
    return connected_components(edges, directed=False)[1]


@dataclass(frozen=True)
class Records:
    ids: np.ndarray
    freq: np.ndarray
    temp: np.ndarray
    b: np.ndarray
    h: np.ndarray | None
    group: np.ndarray

    def rows(self, band, fit):
        require(band in BANDS, "Unknown fitting band")
        allowed = self.freq <= 80 if band == "dense" else self.freq >= 200
        held = self.temp == 50
        if fit:
            allowed &= ~np.isin(self.group, self.group[held])
        return np.flatnonzero(allowed & (~held if fit else held))


@lru_cache(maxsize=1)
def read(material, responses=True):
    """Only read H when explicitly needed for training or scoring."""
    import duckdb

    key, n = SOURCE[material]
    p = Path(os.environ["FLUX_DIR"]) / (material + ".parquet")
    require(file_hash(p) == key, "Wrong transient file")
    query = (
        """select sequence_id, source_row_index, nominal_frequency_hz,
                   temperature_c, b_t"""
        + (", h_a_per_m" if responses else "")
        + """
                from read_parquet(?)
                where material_id = ? and source_collection_id = 'challenge2-static-bht'
                  and split = 'full' and sample_count = 1000 and sampling_frequency_hz = 16000000
                  and sampling_period_s = 6.25e-8 and sampling_metadata_status = 'provided'
                order by source_row_index"""
    )
    with duckdb.connect(config={"threads": 1}) as db:
        rows = db.execute(query, [str(p), material]).fetchall()
    cols = list(zip(*rows, strict=True))
    ids, index, hz, temp = map(np.asarray, cols[:4])
    require(
        len(set(ids)) == n
        and np.array_equal(index, np.arange(n))
        and all(re.fullmatch(r"magnet-transient-[a-f0-9]{32}", k) for k in ids)
        and np.isin(hz, np.array([50, 80, 125, 200, 320, 500, 800]) * 1000).all()
        and np.isin(temp, (25, 50, 70)).all(),
        "Invalid transient identity or metadata",
    )
    signals = [np.asarray(v, dtype="f") for v in cols[4:]]
    for x in signals:
        require(x.shape == (n, 1000) and np.isfinite(x).all(), "Invalid transient")
    return Records(
        ids,
        hz // 1000,
        temp,
        signals[0],
        signals[1] if responses else None,
        component(signals[0]),
    )


def crossing(path, freq):
    """Find later crossings of B0 using B alone, before reading either H."""
    path = path.astype(float)
    s = 1000.0 / freq
    step = max(1, int(16 * s / 40))
    first = np.arange(
        int(np.ceil(PAST * 1.2 * s)), len(path) - int(np.ceil(AHEAD * 0.8 * s)), step
    )
    lag = np.arange(int(np.floor(AHEAD * 0.8 * s)), int(np.ceil(AHEAD * 1.2 * s)))
    j = np.minimum(first[:, None] + lag, len(path) - 2)
    b0 = path[first, None]
    up = (path[j] <= b0) & (path[j + 1] > b0) & (path[first - 1, None] < b0)
    down = (path[j] >= b0) & (path[j + 1] < b0) & (path[first - 1, None] > b0)
    r, c = np.nonzero((up | down) & (first[:, None] + lag == j))
    start = first[r]
    j = j[r, c]
    end = j + (path[start] - path[j]) / (path[j + 1] - path[j])
    d = (end - start) / AHEAD
    direction = np.sign(path[start] - path[start - 1])

    def delta(z):
        return direction * (path[start] - np.interp(z - d, np.arange(len(path)), path))

    left, right = delta(start), delta(end)
    ok = (d >= 0.8 * s) & (d <= 1.2 * s) & (left > 0.0005) & (right > 0.0005)
    ok &= np.maximum(left, right) <= 1.1 * np.minimum(left, right)
    return np.column_stack((start, d))[ok]


@dataclass(frozen=True)
class Window:
    row: np.ndarray
    start: np.ndarray
    d: np.ndarray


def returns(data):
    events = []
    for i in data.rows("dense", False):
        choices = crossing(data.b[i], data.freq[i])
        if len(choices):
            order = np.random.default_rng([300124, int(i)]).permutation(len(choices))
            events.append((i, *choices[order[0]]))
    require(len(events) >= 4, "Too few matched returns")
    row, start, d = map(np.asarray, zip(*events, strict=True))
    return Window(row, start.astype(int), d)


def ordinary(data, band, *, seed=None, size=None):
    """Training windows or one unselected forecast per held trajectory."""
    fit = seed is not None
    rows = data.rows(band, fit)
    rng = np.random.default_rng([300125, seed] if fit else [300126, BANDS.index(band)])
    if fit:
        require(size and len(rows), "Missing fitting rows")
        rows = rng.choice(rows, size)
    d = rng.uniform(0.8, 1.2, len(rows)) * 1000 / data.freq[rows]
    if fit and band == "dense":
        d /= RATIO
    pre = d / RATIO if not fit and band == "dense" else d
    start = rng.integers(
        np.ceil(PAST * pre).astype(int), 1000 - np.ceil(AHEAD * d).astype(int)
    )
    return Window(rows, start, d)


def sample(field, rows, t):
    require((t >= 0).all() and (t <= field.shape[1] - 1).all(), "Outside recording")
    lo = t.astype(int)
    hi = np.ceil(t).astype(int)
    a = field[rows[:, None], lo].astype(float)
    return a + (t - lo) * (field[rows[:, None], hi] - a)


def scales(data, band):
    rows = data.rows(band, True)
    b, h = data.b[rows].astype(float), data.h[rows].astype(float)
    scale = float(np.sqrt(np.mean(h * h)))
    require(scale > 0, "Missing training scale")
    return scale, float(np.sum(b * h) / np.sum(b * b) / scale)


def encode(data, w, normal, *, coarse=False, loop=False, refine=None, limit=None):
    """Hide all H after t0. For refinement keep exactly the same measured history."""
    require(
        refine in (None, "linear", "measured") and (not refine or coarse),
        "Bad sampling",
    )
    scale, slope = normal
    row, start, d = w.row[:limit], w.start[:limit, None], w.d[:limit, None]
    step = d / RATIO if coarse else d
    past = start + step * np.arange(-PAST, 1)
    times = start + d * np.arange(1, AHEAD + 1)
    b, h = sample(data.b, row, past), sample(data.h, row, past) / scale
    known = sample(data.b, row, times)
    if loop:
        require(np.max(abs(known[:, -1] - b[:, -1])) < 1e-10, "Crossing lost")
        known[:, -1] = b[:, -1]
    if refine:
        dense = start + (d / RATIO) * np.arange(1, RATIO * AHEAD + 1)
        if refine == "measured":
            mid = sample(data.b, row, dense)
        else:
            before = np.c_[b[:, -1], known[:, :-1]]
            mid = (
                before[..., None]
                + (known - before)[..., None] * (np.arange(1, RATIO + 1) / RATIO)
            ).reshape(len(row), -1)
        mid[:, RATIO - 1 :: RATIO] = known
        known, times, d = mid, dense, d / RATIO
    x = np.zeros((*times.shape, FEATURES), dtype="f")
    x[:, 0, :META] = np.concatenate((b, h), axis=1)
    x[..., META] = step
    x[..., META + 1] = (data.temp[row, None] - 50) / 25
    x[..., META + 2] = slope
    x[..., META + 3] = known
    x[..., META + 4 :] = d[..., None]
    y = sample(data.h, row, times) / scale - h[:, -1:]
    return x, y[..., None].astype("f")
