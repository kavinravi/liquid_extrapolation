"""Phase recovery in integer units of a turn, including large lifted angles."""

from math import tau
from typing import NamedTuple

import numpy as np

from . import commands, frequency, quadrature

TURN = 1 << 768


def wrap(x):
    return (x + TURN // 2) % TURN - TURN // 2


def designs(length, rng):
    chosen, random = [], []
    p = q = 1
    for j in range(1, length + 1):
        p, q = p + q, p
        u, v = sorted(frequency(rng.integers(2, size=j).tolist()), reverse=True)
        chosen.append((p - 1, q - 1))
        random.append((u - 1, v - 1))
    return chosen, random


def observation(rows, eta):
    angles = []
    for j, (u, v) in enumerate(rows, 1):
        values = []
        for a, b in ((u, v), (v, u)):
            p, q = a + 1, b + 1
            bits = commands(p, q)
            x, y = quadrature(p, q)
            if len(bits) != j or frequency(bits) != (p, q) or (p * x + q * y) % 4 != 3:
                raise ValueError("Inconsistent preparation")
            values.append(wrap(a * eta[0] + b * eta[1]) / TURN)
        angles.append(values)
    radians = tau * np.asarray(angles)
    return np.stack((np.cos(radians), np.sin(radians)), -1)


class Fit(NamedTuple):
    eta: tuple[int, int]
    info: tuple[int, int]
    lifts: list[tuple[int, int]]


def solve(rows, measurements, repeats, *, direct=False):
    """Known offset rows and averaged measurements, with no dependence on the plant."""
    if rows[0] != (1, 0) or measurements.shape != (len(rows), 2, 2):
        raise ValueError("Expected cosine and sine responses starting at length one")
    angles = np.arctan2(measurements[..., 1], measurements[..., 0]) / tau
    order = list(range(len(rows)))
    if not direct:
        order.sort(key=lambda i: rows[i][0])
    lifts = [None] * len(rows)
    eta = (0, 0)
    a = b = g = h = 0
    for j in order:
        u, v = rows[j]
        if direct and j:
            old = lifts[j - 2] if j > 1 else (0, 0)
            pred = tuple(lifts[j - 1][i] + old[i] + sum(lifts[0]) for i in range(2))
        else:
            pred = u * eta[0] + v * eta[1], v * eta[0] + u * eta[1]
        x, y = lifts[j] = tuple(
            z + wrap(round(float(t) * TURN) - z) for z, t in zip(pred, angles[j], strict=True)
        )
        if direct:
            a = b = g = h = 0
        r = int(repeats[j])
        a += r * (u + v) ** 2
        b += r * (u - v) ** 2
        g += r * (u + v) * (x + y)
        h += r * (u - v) * (x - y)
        # Round only after the exact sum/difference solve, to one grid unit.
        eta = tuple((g * b + sign * h * a + a * b) // (2 * a * b) for sign in (1, -1))
    return Fit(eta, (a, b), lifts)


def slips(fit, rows, true_angles):
    """Count measurements lifted to a different branch from the initial representative."""
    a, b = (u + wrap(v - u) for u, v in zip(fit.lifts[0], true_angles, strict=True))
    return np.array(
        [
            [abs(x - u * a - v * b) >= TURN // 2, abs(y - v * a - u * b) >= TURN // 2]
            for (u, v), (x, y) in zip(rows, fit.lifts, strict=True)
        ]
    )


def variance(q, info, noise):
    u, v = q.T
    return (noise**2 / 2) * ((u + v) ** 2 / float(info[0]) + (u - v) ** 2 / float(info[1]))


def score(q, fit, truth, noise):
    """Integrate over the uniform prefix for every test word."""
    delta = np.array([a - b for a, b in zip(fit.eta, truth, strict=True)], dtype=object)
    error = (wrap(q @ delta) / TURN).astype(float)
    var = variance(q.astype(float), fit.info, noise)
    g = np.exp(-0.5 * var)
    plain = 2 * np.sin(np.pi * error) ** 2
    shrunk = 0.5 * (1 - g) ** 2 + g * plain
    return np.stack((error, plain, g, shrunk), 1)
