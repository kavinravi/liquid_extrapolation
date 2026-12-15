"""Dyadic enclosures for every rounded label of the switched, damped oscillator."""

import math

import numpy as np


def setup(params, steps):
    d, g, eta = params
    if not (0.5 <= d <= 0.65 and 1.25 <= g <= 1.5 and 0.35 <= eta <= 1 and 1 <= steps <= 512):
        raise ValueError("Outside the enclosure domain")
    bits = steps + 170
    unit = 1 << bits
    d, g, eta = (int(float(x) * unit) for x in params)
    scales = math.isqrt((d << (2 * bits)) // g), math.isqrt((g << (2 * bits)) // d)
    return bits, unit, d, eta, scales


def trajectory(fixed, pulses, modes):
    bits, unit, d, eta, scales = fixed
    numerator = d << (2 * bits)
    limit = 3 * unit
    q = v = 0
    for u, m in zip(pulses, modes, strict=True):
        s = scales[m]
        energy = ((s * q * q) >> (2 * bits)) + (v * v) // s
        den = unit + ((eta * energy) >> bits)
        rho = math.isqrt(numerator // den)
        q, v = int(u) + (rho * v) // s, -((rho * s * q) >> (2 * bits))
        if abs(q) > limit or abs(v) > limit:
            raise ArithmeticError("Fixed-point coordinates outside proof bounds")
        yield q


def certify(x, y, params):
    if not (
        x.dtype == y.dtype == np.float32
        and x.ndim == 3
        and x.shape[-1] == 3
        and len(x)
        and x.shape[:2] == y.shape[:2]
        and y.shape == (*x.shape[:2], 1)
        and np.isfinite(x).all()
        and np.isfinite(y).all()
        and np.max(np.abs(y)) < 2.5
        and np.max(np.abs(x[..., 0])) <= 0.601
        and np.isin(x[..., 1], [0, 1]).all()
    ):
        raise ValueError("Invalid single-precision commands or labels")
    fixed = setup(params, x.shape[1])
    bits = fixed[0]
    u = np.ldexp(x[..., 0].astype(float), bits)
    m = x[..., 1].astype(np.int8)
    labels = y[..., 0]

    def edge(direction):
        neighbor = np.nextafter(labels, np.float32(direction))
        return np.ldexp(labels.astype(float) + neighbor, bits - 1)

    lower, upper = edge(-np.inf), edge(np.inf)
    slack = 1.0
    for i in range(len(x)):
        position = trajectory(fixed, u[i].tolist(), m[i].tolist())
        for j, (q, lo, hi) in enumerate(
            zip(position, lower[i].tolist(), upper[i].tolist(), strict=True), 1
        ):
            a, b = int(lo), int(hi)
            radius = 1 << (j + 8)
            margin = min(q - a, b - q) - radius
            if margin <= 0:
                raise ArithmeticError(f"Unverified rounding at row {i}, command {j}")
            slack = min(slack, margin / (b - a))
    return dict(bits=bits, values=int(y.size), min_relative_slack=slack)
