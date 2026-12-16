"""Refine the finite horizon lower bound with larger squares and tiled Fourier transforms."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
from scipy.fft import dct, idct, next_fast_len

from harness.storage import require
from scripts import mixing_width as base
from study.run import configure

w = base.w
NAME = "mixing_tail"
RADIUS = 8192
RANKS = np.unique(np.r_[base.RANKS, 1000000])


def tiles(r, block):
    for lo in range(1, r + 1, block):
        hi = min(lo + block - 1, r)
        half = next_fast_len(r + 6 * hi + 64, real=True)
        omega = 6 * np.sin(np.arange(half + 1) * np.pi / (2 * half))
        yield slice(lo, hi + 1), w.characteristic(np.arange(lo, hi + 1)[:, None] * omega)


def step(p, blocks):
    q = np.empty_like(p)
    q[0] = p[0]
    peaks = np.zeros(len(p))
    gap = clipped = 0.0
    for sub, h in blocks:
        a = p[sub]
        f = dct(a, type=1, n=h.shape[1])
        f *= h
        y = idct(f, type=1, overwrite_x=True)
        del f
        clipped -= 4 * y[y < 0].sum()
        np.maximum(y, 0, out=y)
        q[sub] = y[:, : len(p)]
        peaks[sub] = y[:, len(p) :].max(axis=1) / 2
        gap += 2 * abs((2 * a.sum(1) - a[:, 0]) - (2 * y.sum(1) - y[:, 0] - y[:, -1])).sum()
        del y
    require(gap < 1e-10 and clipped < 1e-10, "Mass discrepancy")
    p[:] = 0.5 * (q + q.T)
    return peaks, gap, clipped


def compute(r, block, steps, ranks, archive=None):
    tic = perf_counter()
    require(np.all((ranks > 0) & (ranks % 4 == 0)) and max(ranks) <= w.width(r), "Invalid rank")
    blocks = list(tiles(r, block))
    p = w.start(r)
    size = int(max(ranks)) // 4
    eps = 2 * (np.e / 4) ** (2 * (6 + 64)) / (1 - (np.e / 4) ** 2)
    total = 0.0
    peak = np.zeros(r + 1)
    gap = clipped = 0.0
    for t in range(steps + 1):
        if t:
            peak, gap, clipped = step(p, blocks)
            total += peak.max()
        leading = np.partition(p[1:].ravel(), -size)[-size:].copy()
        leading.sort()
        surviving = w.mass(p)
        top = 4 * leading[::-1].cumsum()[ranks // 4 - 1]
        if archive:
            archive.save(
                f"step_{t}", leading=leading, exit_peak_per_row=peak, survivors=4 * p[1:].sum(1)
            )
        require(0 <= top[0] <= top[-1] <= surviving + 1e-10, "Invalid mode spectrum")
        if t % 4 == 0:
            print(t, float(surviving), round(perf_counter() - tic, 3), flush=True)
        for rank, power in zip(ranks, top, strict=True):
            lost = min(max(0.0, 1 - surviving), rank * total)
            lower = max(0.0, 1 - power - lost - t * eps)
            upper = min(1.0, 1 - power + t * eps)
            yield dict(
                t=t,
                rank=rank,
                lower=lower,
                upper=max(upper, 0.0),
                top=power,
                survival=surviving,
                exit_peak=peak.max(),
                allowance=lost,
                alias=t * eps,
                gap=gap,
                clipped=clipped,
                elapsed_s=perf_counter() - tic,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    configure()
    archive = base.Archive(NAME, args.replay)
    rows = list(compute(RADIUS, 128, base.STEPS, RANKS, archive))
    sources = [
        Path(__file__),
        Path(base.__file__),
        Path(w.__file__),
        base.ROOT / f"notes/{NAME}.md",
    ]
    if args.replay:
        env = json.loads((archive.out / "manifest.json").read_text())["environment"]
        require(
            env["scipy"] == scipy.__version__ and env["numpy_version"] == np.__version__,
            "Changed transform environment",
        )
    else:
        env = base.environment("cpu") | dict(scipy=scipy.__version__, numpy_version=np.__version__)
    archive.finish(dict(bounds=rows), sources, radius=RADIUS, environment=env)
    print(len(rows), max(row["allowance"] for row in rows), flush=True)
