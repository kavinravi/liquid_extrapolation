"""Quadrature of the one-bit information and forecast distance in the lower bound."""

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad
from scipy.optimize import brentq

from harness.storage import require
from scripts.endpoint_study import Archive
from src.pilot import ROOT

STD = 0.01
SPEED = 0.10
SCALE = 0.003


def bump(z):
    r = z * (1 - z)
    return 256 * r**4 * (z - 0.5)


def derivative(z):
    r = z * (1 - z)
    return 256 * r**3 * (r - 8 * (z - 0.5) ** 2)


def inverse(y, a):
    x = y.copy()
    for _ in range(5):
        x -= (x + a * bump(x) - y) / (1 + a * derivative(x))
    return x


@lru_cache
def rule(order):
    z, w = leggauss(order)
    return (z + 1) / 2, w / 2


def integral(z, a, order):
    """Squared motion in coordinates scaled by k, divided by the squared bump amplitude."""
    require(np.all(z >= 0) and a > 0, "Invalid scaled shift")
    r, w = rule(order)
    y = np.minimum(1.0, z)[:, None]
    right = inverse(1 - y, a)
    last = inverse(y, a)
    u = right * r
    v = inverse(u + a * bump(u) + y, a)
    # Partition into starts and endpoints in the patch, starts only, and endpoints only.
    both = right[:, 0] * ((bump(u) - bump(v)) ** 2 @ w)
    start = (1 - right[:, 0]) * (bump(right + (1 - right) * r) ** 2 @ w)
    x = last * r
    end = last[:, 0] * ((bump(x) ** 2 * (1 + a * derivative(x))) @ w)
    return np.stack([both, start, end], axis=1)


def direct(z, k, a):
    """Whole-domain integral, using root bracketing without a change of variables."""

    def one(x):
        q = bump(x) if x < 1 else 0.0
        y = (x + a * q + z) % k
        if y >= 1:
            return q * q
        v = brentq(lambda p: p + a * bump(p) - y, 0.0, 1.0, xtol=1e-15)
        return (q - bump(v)) ** 2

    return quad(one, 0.0, k, points=[1.0, k - z, min(k, k - z + 1)], epsabs=1e-13, epsrel=1e-11)[0]


def design(n, t):
    require(n >= 128 and 0 < t <= 1, "Outside hard-pair grid")
    h = n ** (-1 / 7)
    k = int(np.ceil(n ** (1 / 7) if t <= h else (n * t**2) ** (1 / 5)))
    c = SPEED * min(1.0, 1 / (k * t))
    a = SCALE / (c * k**2)
    require(k >= 2 and 2 * k * c <= k - 1 and 0 < a <= 0.03, "Patch interaction")
    return k, c, a


def check(n, t, order):
    k, c, a = design(n, t)
    r, w = rule(order)
    u = k * c
    # On the remaining part of the interval the start and end patches are disjoint.
    width = max(0.0, min(u, 1 - u))
    z = np.r_[u * t, u + width * r, max(1.0, u)]
    weight = np.r_[0.0, width / u * w, 1 - width / u]
    terms = integral(z, a, order)
    energy = terms.sum(1) * a**2
    forecast = energy[0] / k**2
    information = n * (weight @ energy) / (2 * STD**2 * k**3)
    derivative_h = 1 + a * derivative(r)
    speed_delta = c * (1 / derivative_h - 1)
    velocity = w @ speed_delta**2
    rate = min(t * t * n ** (-4 / 7), t ** (2 / 5) * n ** (-4 / 5))
    v = inverse(r, a)
    err = np.abs(v + a * bump(v) - r).max()
    require(
        err < 1e-14 and derivative_h.min() > 0.95 and 0 < information < 0.5 and forecast > 0,
        "Uncontrolled coordinate change or information",
    )
    meta = dict(
        k=k,
        speed=c,
        amplitude=a / k,
        forecast=forecast,
        information=information,
        target=rate,
        ratio=forecast / rate,
        velocity=velocity,
        velocity_ratio=velocity * n ** (4 / 7),
        slope=derivative_h.min(),
        inverse_error=err,
    )
    return meta, dict(
        r=r,
        w=w,
        z=z,
        weight=weight,
        terms=terms,
        velocity=speed_delta,
        derivative=derivative_h,
        inverse=v,
    )


def run(replay):
    arch = Archive("endpoint_rate_check", replay)
    rows = []
    for j in range(7, 41, 3):
        n = 2**j
        for m in (*range(14), -1):
            t = 2.0 ** (-m) if m >= 0 else n ** (-1 / 7)
            coarse, x = check(n, t, 24)
            fine, y = check(n, t, 48)
            row = dict(j=j, m=m, n=n, t=t, **fine)
            for key in ("forecast", "velocity", "information"):
                row["coarse_" + key] = coarse[key]
                row["change_" + key] = abs(coarse[key] / fine[key] - 1)
            if j in (7, 19, 40) and m in (0, 4, 13, -1):
                k, c, a = design(n, t)
                for i, tag in enumerate(("query", "early", "late")):
                    point = (0, 1, -2)[i]
                    reference = direct(y["z"][point], k, a)
                    row["direct_" + tag] = reference
                    np.testing.assert_allclose(
                        y["terms"][point].sum(), reference, atol=2e-12, rtol=1e-9
                    )
            rows.append(row)
            arch.save(f"{j}_{m}", **y, **{"coarse_" + key: value for key, value in x.items()})
    require(len(rows) == 180, "Wrong rate grid")
    arch.finish(dict(scores=rows), [Path(__file__), ROOT / "notes/endpoint_rate_check.md"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    run(**vars(parser.parse_args()))
