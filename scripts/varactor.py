"""Synthetic measurements for pulse-width selection from external junction profiles."""

import argparse
from pathlib import Path

import numpy as np

from capacitance.data import HOLD, PROBES, probes, queries, readings
from harness.storage import require
from scripts.sweep_summary import OUT
from study.run import file_hash

PDF = "f07a724830393d0be7c94613403983483acd80e0d6935c4e1ebd9a277aa6c9cc"
COUNT = 51
TIMES = np.r_[0.0, HOLD * 2 ** (np.arange(-48, 57) / 8)].astype("f")
PANEL = [0, 49, 65, 97]
CONDITIONS = ("clean", "rounded")
SUPPORT = OUT / "varactor_support.npy"
TARGET = OUT / "varactor_target.npy"


def profiles(path):
    from pypdfium2 import PdfDocument

    require(file_hash(path) == PDF, "Different source revision")
    doc = PdfDocument(path)
    values = []
    for i in (2, 3):
        page = doc[i]
        text = page.get_textpage()
        lines = [
            line.split()
            for line in text.get_text_range().splitlines()
            if line.strip().startswith("SMV")
        ]
        require(
            len(lines) == (30 if i == 2 else 21) and all(len(r) == 6 for r in lines),
            "Table layout changed",
        )
        values.extend(lines)
    p = np.array([row[1:-1] for row in values], dtype=float)
    require(
        len(set(row[0] for row in values)) == COUNT
        and len(np.unique(p, axis=0)) == COUNT
        and np.all(p[:, :3] > 0)
        and np.all(p[:, 3] >= 0)
        and np.isfinite(p).all(),
        "Invalid junction profiles",
    )
    return p


def law(v, p):
    a, b, m, c = p.T
    return (c + a * np.exp(-m * np.log1p((1 + 3 * v) / b))) / 10


def solve(p, initial, source, times, scale=1.0):
    from scipy.integrate import solve_ivp

    times = np.array(times, dtype=float)

    def ode(t, z):
        v = source + (initial - source) * np.exp(-z)
        return scale / law(v, p)

    sol = solve_ivp(
        ode,
        (0, times[-1]),
        np.zeros(len(p)),
        t_eval=times,
        rtol=1e-11,
        atol=1e-13,
        method="DOP853",
    )
    require(
        sol.success and np.isfinite(sol.y).all() and np.all(sol.y >= 0),
        "Pulse integration failed",
    )
    return initial - (source - initial) * np.expm1(-sol.y.T)


def simulate(p):
    ref = probes(np.random.default_rng(166021), np.ones((1, 4)))
    rows = np.broadcast_to(ref, (len(p), PROBES, 6)).astype(float)
    x, y, t = rows[..., 0], rows[..., 1], rows[..., 5]
    obs = solve(
        p.repeat(PROBES, axis=0), y.ravel(), x.ravel(), [1.0], t.ravel()
    ).reshape(y.shape)
    cal = np.stack([readings(y, x, t, v) for v in (obs, np.round(obs * 1023) / 1023)])
    target = np.stack([solve(p, 1.0 - u, u, TIMES).T for u in (1.0, 0.0)], axis=1)
    require(
        np.all(np.diff(target[:, 0]) >= -1e-13)
        and np.all(np.diff(target[:, 1]) <= 1e-13),
        "Nonmonotone trajectory",
    )
    return cal, target


def features(support):
    """Device, direction, duration. No part labels, profile coefficients or target readings."""
    require(
        support.dtype == np.float32
        and support.ndim == 3
        and support.shape[1:] == (PROBES, 6)
        and np.isfinite(support).all(),
        "Invalid calibration tokens",
    )
    n = len(TIMES)
    x = np.tile(np.repeat([1.0, 0.0], n), len(support))
    cmd = queries(1.0 - x, x[:, None], np.tile(TIMES, 2 * len(support))[:, None])
    return np.concatenate([support.repeat(n * 2, axis=0), cmd], axis=1)


def prepare(path, record):
    for file, values in zip((SUPPORT, TARGET), simulate(profiles(path)), strict=True):
        if record:
            with file.open("xb") as f:
                np.save(f, values, allow_pickle=False)
        np.testing.assert_array_equal(
            np.load(file, allow_pickle=False), values, strict=True
        )
        print(file.name, values.shape, file_hash(file))


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("pdf", type=Path)
    a.add_argument("--record", action="store_true")
    args = a.parse_args()
    prepare(args.pdf, args.record)
