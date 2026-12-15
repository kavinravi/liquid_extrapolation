"""Active probes and rational enclosures from binary32 observations alone."""

import math
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations, product

import numpy as np

from extension.flow import STEP


@dataclass(frozen=True)
class Interval:
    lo: Fraction
    hi: Fraction

    def __post_init__(self):
        if self.lo > self.hi:
            raise ArithmeticError("Empty coefficient interval")

    def __add__(self, other):
        return Interval(self.lo + other.lo, self.hi + other.hi)

    def __sub__(self, other):
        return Interval(self.lo - other.hi, self.hi - other.lo)

    def __mul__(self, other):
        corners = [x * y for x, y in product((self.lo, self.hi), (other.lo, other.hi))]
        return Interval(min(corners), max(corners))

    def __truediv__(self, other):
        if other.lo <= 0 <= other.hi:
            raise ArithmeticError("Interval denominator contains zero")
        return self * Interval(Fraction(1) / other.hi, Fraction(1) / other.lo)

    def sqrt(self):
        if self.lo < 0:
            raise ArithmeticError("Invalid square root interval")

        def bound(x):
            return math.isqrt((x.numerator << 320) // x.denominator)

        return Interval(Fraction(bound(self.lo), 1 << 160), Fraction(bound(self.hi) + 1, 1 << 160))

    def meet(self, other):
        return Interval(max(self.lo, other.lo), min(self.hi, other.hi))

    def estimate(self):
        mid = float((self.lo + self.hi) / 2)
        if self.lo <= mid <= self.hi:
            only = self.lo > math.nextafter(mid, -math.inf) and self.hi < math.nextafter(
                mid, math.inf
            )
            return mid, only
        return mid, False


def point(x):
    q = Fraction(x)
    return Interval(q, q)


def cell(x):
    if not np.isfinite(x) or np.float32(x) != x:
        raise ValueError("Expected a binary32 measurement")
    x = np.float32(x)
    a, b = [Fraction(float(np.nextafter(x, np.float32(d)))) for d in (-np.inf, np.inf)]
    c = Fraction(float(x))
    return Interval((c + a) / 2, (c + b) / 2)


def collect(sensor, active):
    """The sensor is the only data source. Each call starts from rest."""
    data = {}
    for i in (0, 1):
        for magnitude in (2, 6) if active else range(1, 7):
            x = magnitude / 16

            def response(length, p=0.0, q=0.0):
                commands = np.zeros((length, 3), np.float32)
                commands[:, 2] = STEP
                commands[0, 0] = x
                commands[1, 1] = i
                commands[2, 0] = p
                if length == 5:
                    commands[3, 1] = 1
                    commands[4, 0] = q
                if abs(commands[:, 0]).max() > 0.6:
                    raise ValueError("Illegal excitation")
                return sensor(commands)

            if active:
                c = float(response(3)[2])
                v = float(response(5, -c)[4])
                w = float(response(5, -c, -v)[4])
                data[i, x] = c, v, w
            else:
                data[i, x] = (float(response(3 if magnitude <= 2 else 5)[2]),)
    return data


def fit(observations, mode):
    one = point(1)
    rows = []
    for (i, x), y in observations.items():
        if i == mode:
            ratio = point(x) / y
            rows.append((point(x * x), ratio * ratio))
    if len(rows) < 2:
        raise ValueError("Need at least two amplitudes per mode")
    a = Interval(*map(Fraction, (0.5, 0.65) if mode == 0 else (1.25, 1.5)))
    b = Interval(Fraction(0), Fraction(5))
    for (x, y), (z, w) in combinations(rows, 2):
        slope = (w - y) / (z - x)
        intercept = (z * y - x * w) / (z - x)
        a = a.meet(one / intercept.sqrt())
        b = b.meet(slope / intercept)
    return a, b


def infer(data, stage):
    if stage not in ("passive", "one", "two", "three"):
        raise ValueError(stage)
    observations = {key: cell(item[0]) for key, item in data.items()}
    (d, low), (g, high) = (fit(observations, i) for i in (0, 1))
    for round_id in range(2, {"passive": 1, "one": 1, "two": 2, "three": 3}[stage] + 1):
        for _ in range(4):
            for key, (c, v, w) in data.items():
                z = cell(v)
                if round_id == 3:
                    z = z.meet(point(v) + cell(w))
                estimate = point(c) - z / (g * g - high * z * z).sqrt()
                observations[key] = observations[key].meet(estimate)
            (d, low), (g, high) = (fit(observations, i) for i in (0, 1))
    s = (g / d).sqrt()
    eta = Interval(Fraction(0.35), Fraction(1))
    eta = eta.meet(high / ((point(1) + g) * s)).meet(low * s / (point(1) + d))
    return d, g, eta
