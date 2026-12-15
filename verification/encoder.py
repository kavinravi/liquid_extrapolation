"""Enclose the fixed symbol encoder with integer intervals, measured in units of 2**-80."""

from math import isqrt

import numpy as np

S = 1 << 80
_NUM, _DEN = (1e-5).as_integer_ratio()
# Include both the written rational and the exact binary64 LayerNorm epsilon.
EPS_LO = min(S * S // 100000, S * S * _NUM // _DEN)
EPS_HI = max(-((-S * S) // 100000), -((-S * S * _NUM) // _DEN))


def exact(x):
    u = np.asarray(x, dtype=np.float64) * float(S)
    assert np.isfinite(u).all() and (u == np.trunc(u)).all()
    return np.frompyfunc(int, 1, 1)(u)


def product(a, b):
    pairs = [x * y for x in a for y in b]
    return np.minimum.reduce(pairs) // S, -((-np.maximum.reduce(pairs)) // S)


def logistic(x):
    """Enclose 1/(1+exp(-x/S)), using rational bounds for exp(abs(x/S)/128)."""
    u = abs(x)
    if u > 64 * S:
        return (0, 1) if x < 0 else (S - 1, S)
    lower = upper = a = b = S
    for i in range(1, 23):
        den = 128 * i * S
        a = (a * u) // den
        b = (b * u + den - 1) // den
        lower += a
        upper += b
    upper += 1  # 2 (1/2)^23 / 23! < 1/S.
    for _ in range(7):
        lower = lower * lower // S
        upper = -((-upper * upper) // S)
    low, high = (S * S) // (S + upper), -((-S * S) // (S + lower))
    return (low, high) if x < 0 else (S - high, S - low)


def fixed_encoder(weights):
    """Return residual and cell offsets with absolute errors below 1e-13 per coordinate."""
    w = {k: exact(x) for k, x in weights.items() if k != "slopes"}

    def linear(bounds, name, columns=slice(None)):
        a, b = bounds
        matrix = w[name + ".weight"][:, columns].T
        plus, minus = np.maximum(matrix, 0), np.minimum(matrix, 0)
        lo = a @ plus + b @ minus
        hi = b @ plus + a @ minus
        offset = w[name + ".bias"]
        return lo // S + offset, -((-hi) // S) + offset

    def norm(bounds, name):
        lo, hi = bounds
        width = lo.shape[1]
        x = lo + (-hi.sum(1, keepdims=True)) // width
        y = hi - lo.sum(1, keepdims=True) // width
        a = np.where((x <= 0) & (y >= 0), 0, np.minimum(x * x, y * y))
        b = np.maximum(x * x, y * y)
        sqrt = np.frompyfunc(isqrt, 1, 1)
        low = sqrt(a.sum(1, keepdims=True) // width + EPS_LO)
        high = sqrt(-((-b.sum(1, keepdims=True)) // width) + EPS_HI) + 1
        scale = w[name + ".weight"]
        iv = product((x, y), (S * S // high, -((-S * S) // low)))
        return tuple(v + w[name + ".bias"] for v in product(iv, (scale, scale)))

    def collapse(t):
        a, b = t
        assert (a <= b).all() and (b - a).max() < S // 10**14
        x = np.asarray((a + b) / (2 * S), dtype=np.float64)
        assert np.abs(x).max() < 10
        return x

    z = w["embed.weight"].T + w["embed.bias"]
    pair = norm((z, z), "first.0")
    for layer in (1, 3, 5):
        lo, hi = linear(pair, f"first.{layer}")
        left = np.frompyfunc(lambda x: logistic(x)[0], 1, 1)(lo)
        right = np.frompyfunc(lambda x: logistic(x)[1], 1, 1)(hi)
        pair = product((lo, hi), (left, right))
    residual = tuple(v + z for v in linear(pair, "first.7"))
    offset = linear(norm(residual, "norm"), "cell.backbone", slice(0, 64))
    return collapse(residual), collapse(offset)
