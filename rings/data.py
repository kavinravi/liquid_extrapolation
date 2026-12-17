"""Paired sinusoidal training and held-out excitation of a FeSi ring."""

import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from harness.storage import require
from scripts.ring_extract import SAMPLES, checksum

DIGEST = "c84564b98a38e8b71162ad29b2b23c64cc22b5a83c21636288f624d495bddaa4"
N = 32
LENGTH = 2 * N
SCALE = 100
OFFSETS = (0, 2, 4, 6)
TASK_NAMES = ("ring_time", "ring_speed", "ring_travel", "ring_step")


@lru_cache(maxsize=1)
def records():
    p = Path(os.getenv("RING_FILE", "results/local/inputs/rings.npz"))
    require(checksum(p) == DIGEST, "Use the verified Zenodo ring reduction")
    with np.load(p, allow_pickle=False) as src:
        return {k: src[k] for k in src.files}


def split(name):
    if not name.startswith("35/"):
        return
    if name.startswith("35/PWM_B1_0p75T_"):
        return "pwm"
    if name.startswith("35/SIN_"):
        hz = int(name.split("_f_")[1][:-2])
        if hz in (50, 100, 200, 400):
            return "train"
        if hz in (150, 250, 300, 350):
            return "id"
        if hz in (10, 20):
            return "slow"
        if hz == 1000:
            return "fast"


def groups():
    names = records()["names"]
    plan = {"train": 42, "id": 12, "slow": 6, "fast": 18, "pwm": 35}
    result = {
        k: np.array([i for i, s in enumerate(names) if split(s) == k]) for k in plan
    }
    require(
        {k: len(v) for k, v in result.items()} == plan, "Wrong measurement partition"
    )
    return result


def traces(data, ids, phase):
    """Two copies of one periodic trace. Use exactly the recorded sampling instants."""
    step = SAMPLES // N
    k = (phase[:, None] + np.arange(N) * step) % SAMPLES
    samples = data["loops"][ids[:, None], k].astype(float)
    t, b, h = samples.transpose(2, 0, 1)
    dt = t - np.roll(t, 1, axis=1)
    dt += data["seconds"][ids, None] * (dt < 0)
    require(np.all(dt > 0), "Invalid phase grid")
    return b, h, dt


def encoding(b, dt, task):
    require(task in TASK_NAMES, "Unknown driver")
    db = b - np.roll(b, 1, axis=1)
    slope = np.arcsinh(db / dt / 500) * 0.5 if task != "ring_time" else np.zeros_like(b)
    if task == "ring_travel":
        clock = np.maximum(1e-5, 8 * np.abs(db))
    elif task == "ring_step":
        clock = np.ones_like(dt)
    else:
        clock = 200 * N * dt
    return np.stack((b, slope, clock * 0.25), axis=-1).astype("f")


def sequence(data, ids, phase, task):
    b, h, dt = traces(data, ids, phase)
    x = encoding(b, dt, task)
    y = (h[..., None] / SCALE).astype("f")
    return tuple(np.tile(v, (1, 2, 1)) for v in (x, y))


def training(ids, n, seed):
    rng = np.random.default_rng([159001, seed])
    return rng.choice(ids, n), rng.integers(SAMPLES, size=n)


def testing(ids, limit):
    return np.repeat(ids[:limit], len(OFFSETS)), np.tile(OFFSETS, len(ids[:limit]))


def rms(x):
    return float(np.mean(x**2) ** 0.5)


def metrics(b, h, p, dense):
    """Last complete cycle. Work is a signed closed trapezoidal integral."""
    require(
        b.shape == h.shape == p.shape
        and len(dense) == len(b)
        and len(b) % len(OFFSETS) == 0,
        "Unpaired phases",
    )
    w = (np.roll(b, -1, axis=1) - np.roll(b, 1, axis=1)) * 0.5
    area = (w * h).sum(1)
    estimate = (w * p).sum(1)
    norm = (w * w).sum(1)
    require((norm > 0).all(), "Degenerate flux loop")
    residual = (area / norm)[:, None] * w

    def fraction(err, ref):
        denominator = np.abs(ref).sum()
        require(denominator > 0, "Undefined relative work error")
        return float(np.abs(err).sum() / denominator)

    err = p - h
    out = dict(
        rmse=rms(err),
        zero=rms(h),
        mae=float(np.abs(err).mean()),
        floor=rms(residual),
        work=fraction(estimate - area, area),
        dense=fraction(estimate - dense, dense),
        sampling=fraction(area - dense, dense),
        negative=float(np.mean(estimate < 0)),
    )
    phases = len(OFFSETS)
    for j in range(len(area) // phases):
        sl = slice(j * phases, (j + 1) * phases)
        out[f"rmse_{j}"] = rms(err[sl])
        out[f"work_{j}"] = fraction(estimate[sl] - area[sl], area[sl])
        out[f"dense_{j}"] = fraction(estimate[sl] - dense[sl], dense[sl])
    return out


def summarize(raw, truth):
    data = records()
    indices = groups()
    results = {}
    for k, y in truth.items():
        cases = len(y) // len(OFFSETS)
        ids, phase = testing(indices[k], cases)
        b, h, _ = traces(data, ids, phase)
        require(
            np.array_equal((h / SCALE).astype("f"), y[:, -N:, 0]),
            "Mismatched ring labels",
        )
        p = raw[k].astype(float)[..., 0] * SCALE
        r = metrics(b, h, p[:, -N:], data["area"][ids])
        r["first"] = rms(p[:, :N] - h)
        r["repeat"] = rms(p[:, :N] - p[:, -N:])
        results[k] = r
    return results
