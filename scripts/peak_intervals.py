"""Exact rational envelopes of fitted peak models after five neutral commands."""

from fractions import Fraction as F
from math import floor, ceil

import numpy as np

from harness.storage import require
from latching.cells import Direct, Graft, Memory
from latching.data import TESTS, encode, probes
from scripts.excitation import Interval, point
from scripts.simplex_certificate import S, exp_minus

UNIT = 1 << 26
M = TESTS["eight"][0] + 1
GUARD = 5
RULES = ("adaptive", "free", "viscous", "instant")
ONE = point(1)


def bounds(x, unit=UNIT):
    return floor(x.lo * unit), ceil(x.hi * unit)


def rounded(x):
    a, b = bounds(x, S)
    return Interval(F(a, S), F(b, S))


def exponential(x):
    def value(t):
        a, b = exp_minus(abs(t))
        y = Interval(F(a, S), F(b, S))
        return y if t <= 0 else ONE / y

    return Interval(value(x.lo).lo, value(x.hi).hi)


def sigmoid(x):
    return rounded(ONE / (ONE + exponential(point(0) - x)))


def linear(layer, x, start=0):
    # Use the common denominator 2**149 for all finite binary32 parameters.
    values = [bounds(v, S) for v in x]
    output = []
    for row, bias in zip(
        layer.weight[start:].tolist(), layer.bias[start:].tolist(), strict=True
    ):
        p, q = bias.as_integer_ratio()
        require((1 << 149) % q == 0, "Bias outside the exact working grid")
        lo = hi = p * (S * (1 << 149) // q)
        for w, (a, b) in zip(row, values, strict=True):
            p, q = w.as_integer_ratio()
            require((1 << 149) % q == 0, "Weight outside the exact working grid")
            d = p * ((1 << 149) // q)
            if w < 0:
                a, b = b, a
            lo += d * a
            hi += d * b
        output.append(rounded(Interval(F(lo, S << 149), F(hi, S << 149))))
    return output


def norm(layer, x):
    n = point(len(x))
    avg = sum(x, point(0)) / n
    centered = [a - avg for a in x]
    variance = sum((a * a for a in centered), point(0)) / n
    # Cover both epsilon as printed in the model and its stored Python value.
    require(layer.eps == 1e-5, "Unrecognized normalization")
    std = (variance + Interval(F(1, 100000), F(layer.eps))).sqrt()
    return [
        rounded(a / std * point(w) + point(b))
        for a, w, b in zip(
            centered, layer.weight.tolist(), layer.bias.tolist(), strict=True
        )
    ]


def plus(x, y):
    return [a + b for a, b in zip(x, y, strict=True)]


def terminal(net):
    """Readout on the last token. All unmasked values within each head agree."""
    if isinstance(net, Direct):
        return (
            net.memory,
            point(net.read.bias.item()),
            [point(w) for w in net.read.weight[0].tolist()],
        )
    require(isinstance(net, Graft) and not net.full, "Terminal readout must be local")
    z = linear(net.embed, [point(0)] * 3 + [ONE - exponential(point(-16))])
    for b in (net.first, net.last):
        v = linear(b.qkv, norm(b.attn_norm, z), 2 * len(z))
        z = plus(z, linear(b.out, v))
        h = norm(b.sub_norm, z)
        if b is net.first:
            up = linear(b.sub.up, h)
            u = [
                rounded(g * sigmoid(g) * a)
                for g, a in zip(up[: 2 * len(z)], up[2 * len(z) :], strict=True)
            ]
            z = plus(z, linear(b.sub.down, u))
    branch = net.last.sub
    gates = linear(branch.gate, h)
    require(branch.down.bias is None, "Unexpected state bias")
    weights = []
    for gate, column in zip(gates, branch.down.weight.T.tolist(), strict=True):
        coef = sum(
            F(a) * F(b)
            for a, b in zip(column, net.head.weight[0].tolist(), strict=True)
        )
        weights.append(point(coef) * (point("0.2") + point("1.6") * sigmoid(gate)))
    return branch.memory, linear(net.head, z)[0], weights


def sequences(split):
    """Token indices including the one initialization and paired reversed runs."""
    d, repeat, _ = TESTS[split]
    m = d + 1
    for sign in (1, -1):
        for j in range(1, m + 1):
            for first in (j, j - 1):
                yield [0 if sign == 1 else m, sign * first] + [
                    sign * max(j - 1 - i, 0) for i in range(m) for _ in range(repeat)
                ]


def grid(basis, split="eight"):
    m = TESTS[split][0] + 1
    x = np.arange(-m, m + 1)[None, :] / m
    a = encode(x, 0.7 * np.sin(5 * x), np.abs(x) > 0.6, np.full_like(x, 16), basis)[0]
    block = probes(TESTS[split], basis)
    require(
        np.all(block[:, -GUARD:, :3] == 0) and np.all(block[..., 4] == 16),
        "Missing neutral suffix",
    )
    # Check each token's associated level, not just the set of possible sensors.
    levels = np.tile(np.asarray(list(sequences(split))), (3, 1))
    require(np.array_equal(a[levels + m, :3], block[..., :3]), "Wrong pulse alphabet")
    return a[:, :3].tolist()


def residual(v, rule):
    if rule == "instant":
        return F(0)
    require(v.hi < 20, "Softplus outside smooth region")
    # exp(-16*(.2 + 1.5 log(1+exp(v)))).
    return exponential(point("-3.2")).hi / (1 + exponential(point(v.lo)).lo) ** 24


def radius(u):
    return point(".08") + point(".84") * sigmoid(u)


def clamp(x):
    return max(0, min(1, x))


def strip(c, u, v, rule):
    r = radius(u)
    rho = residual(v, rule)
    a, b = c - r, c + r
    # Lower and upper projections enclose the entire time range [16,infinity).
    return (
        floor(UNIT * clamp(a.lo) * (1 - rho)),
        floor(UNIT * clamp(b.lo)),
        ceil(UNIT * clamp(a.hi)),
        ceil(UNIT * (clamp(b.hi) * (1 - rho) + rho)),
    )


def affine(row, sensors, b):
    return sum(
        (point(w) * point(x) for w, x in zip(row, sensors, strict=True)), point(b)
    )


def range_on_square(row, bias, basis, subtract_x=False):
    a, b = (affine(row[:2], x, 0).lo for x in basis.tolist())
    rad = (
        abs(a - int(subtract_x))
        + abs(b)
        + (abs(F(row[0])) + abs(F(row[1]))) / (1 << 22)
    )
    m = F(row[2]) if len(row) == 3 else F(0)
    return Interval(F(bias) - rad + min(0, m), F(bias) + rad + max(0, m))


def deviation(d, u, v, rule):
    r = radius(u) - point(".5")
    e = max(abs(d.lo), abs(d.hi)) + max(abs(r.lo), abs(r.hi)) + residual(v, rule)
    return ceil(UNIT * clamp(e))


def enclose(net, basis, alphabet):
    mem, intercept, weights = terminal(net)
    require(isinstance(mem, Memory) and mem.rule in RULES, "Unsupported dynamics")
    n = len(weights)
    layer = mem.coefficients
    rows = layer.weight.tolist()
    bias = layer.bias.tolist()
    summary = np.zeros((9, 3 + 4 * len(alphabet)), dtype=np.int64)
    summary[0, :2] = bounds(intercept)
    for i, (direction, w) in enumerate(
        zip(mem.direction.weight.tolist(), weights, strict=True)
    ):
        r = summary[i + 1]
        r[:2] = bounds(w)
        r[2] = deviation(
            range_on_square(direction, 0, basis, True),
            range_on_square(rows[i], bias[i], basis),
            range_on_square(rows[n + i], bias[n + i], basis),
            mem.rule,
        )
        for j, obs in enumerate(alphabet):
            c = affine(direction, obs[:2], ".5")
            u = affine(rows[i], obs, bias[i])
            v = affine(rows[n + i], obs, bias[n + i])
            r[3 + 4 * j : 7 + 4 * j] = strip(c, u, v, mem.rule)
    return summary
