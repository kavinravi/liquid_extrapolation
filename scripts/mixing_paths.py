"""Sample the backward energy walk, keeping integer coordinates and every chosen shift."""

from bisect import bisect_right
from math import log, pi, sqrt
from random import Random

import numpy as np
from scipy.fft import idct, next_fast_len

from harness.storage import require
from scripts import mixing_walk as walk


def shifts(index):
    """CDF of the magnitude, using symmetry. Last mesh entry has a single sign modulo the period."""
    require(index > 0, "Nonpositive index")
    half = next_fast_len(6 * index + 64, real=True)
    t = np.arange(half + 1) * (np.pi / half)
    pmf = idct(walk.characteristic(6 * index * np.sin(t / 2)), type=1)
    pmf[1:-1] *= 2
    clip = -pmf[pmf < 0].sum()
    gap = abs(pmf.sum() - 1)
    second = pmf @ np.arange(half + 1) ** 2 / index**2
    require(clip < 1e-11 and gap < 1e-11 and abs(second - 1.5) < 1e-9, "Bad frequency mass")
    part = np.cumsum(np.maximum(pmf, 0))
    return part / part[-1], (half, clip, gap, second)


def tv(index):
    """Bound on variation between the true kernel and the density sampled on the integer mesh."""
    # The bound decreases in u. Clamp its argument before conversion to floating point.
    u = min(3 * index, 1 << 512)
    g = 16 * (pi / 2) ** 2.5 / 24
    h = 16 + 24 * g
    polar = sqrt(0.75 * g ** (4 / 3) * h ** (2 / 3) / pi) * u ** (-11 / 6)
    alias = 32 * (5 / 3) * (pi * u) ** -2.5
    return min(1.0, sqrt(2 * u + 1) * (polar + alias) + alias)


def integer_shift(rng, index):
    """Exact rejection under random bits, including large integer coordinates."""
    u = 3 * index
    top = u * u
    cube = top**3
    while True:
        b = rng.randrange(-u, u + 1)
        weight = (top - b * b) ** 3 << 64
        v = rng.getrandbits(32)
        while v * v * cube < weight:
            if (v + 1) ** 2 * cube <= weight:
                return b
            v = (v << 32) | rng.getrandbits(32)
            weight <<= 64


def table(limit):
    cdf = [np.ones(1)]
    details = []
    for index in range(1, limit + 1):
        row, info = shifts(index)
        cdf.append(row)
        details.append(info)
    return cdf, np.asarray(details)


def sample(seed, count, times, cdf):
    """Start at (1,0). A change of starting sign or coordinate does not change radial statistics."""
    require(count > 0 and min(times) > 0 and list(times) == sorted(set(times)), "Invalid size")
    rng = Random(seed)
    steps = max(times)
    due = set(times)
    radii = np.zeros((count, steps + 1))
    cost = np.zeros((count, len(times)))
    codes = np.empty((count, steps), dtype=np.uint16)
    payload = bytearray()
    for row in range(count):
        a = [1, 0]
        error = pos = 0
        for step in range(1, steps + 1):
            hold = rng.getrandbits(1)
            index = abs(a[hold])
            if not index:
                shift = 0
            elif index < len(cdf):
                b = bisect_right(cdf[index], rng.random())
                shift = b if rng.getrandbits(1) else -b
            else:
                shift = integer_shift(rng, index)
                error += tv(index)
            a[1 - hold] += shift
            size = (shift.bit_length() + 7) // 8
            codes[row, step - 1] = (size << 2) | ((shift < 0) << 1) | hold
            payload.extend(abs(shift).to_bytes(size, "little"))
            radii[row, step] = 0.5 * log(a[0] ** 2 + a[1] ** 2)
            if step in due:
                cost[row, pos] = error
                pos += 1
    require(np.isfinite(radii).all() and np.all(radii >= 0), "Invalid log radius")
    return dict(codes=codes, magnitudes=np.frombuffer(payload, np.uint8), logr=radii, cost=cost)
