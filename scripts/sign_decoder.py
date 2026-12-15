"""Decode noisy signs of the switched oscillator using outward-rounded intervals."""

from fractions import Fraction
from math import isqrt
from operator import index

from scripts.excitation import Interval, fit, point

PROBES = ((0, 1 / 8), (0, 3 / 8), (1, 1 / 8), (1, 3 / 8))
BITS = 112
SCALE = 1 << BITS
PULSE = SCALE // 128
NOISE = SCALE // 512
RADIUS = 11 * SCALE // 1024
STEPS = 224


def bisect(signs):
    lo, hi = 0, 72
    for s in signs:
        mid = (lo + hi) // 2
        if s == 1:
            hi = mid
        elif s == -1:
            lo = mid
        else:
            raise ValueError("Expected sign bits")
    return lo, hi


def floor(x):
    return x.numerator * SCALE // x.denominator


def bounds(box):
    return floor(box.lo), -floor(-box.hi)


def interval(lo, hi):
    return Interval(Fraction(lo, SCALE), Fraction(hi, SCALE))


def inverse(z, g, b, upper):
    """One directed bound on -z / sqrt(g² - b z²), with arguments in SCALE units."""
    if z == 0:
        return 0
    small = (z > 0) == upper
    gain, curve = (g[1], b[0]) if small else (g[0], b[1])
    den = gain * gain * SCALE - curve * z * z
    if den <= 0:
        raise ArithmeticError("Invalid inverse")
    magnitude = isqrt((z * z << (3 * BITS)) // den)
    if not small:
        magnitude += 1
    return -magnitude if z > 0 else magnitude


def response(bits, g, b, error):
    # Only the terminal bound and known command signs enter the backward recurrence.
    radius = RADIUS + error
    lo, hi = -radius, radius
    for s in reversed(bits[7:]):
        pulse = s * PULSE
        lo, hi = (
            max(-radius, inverse(hi - pulse + error, g, b, False)),
            min(radius, inverse(lo - pulse - error, g, b, True)),
        )
        if s == 1:
            lo = max(lo, -NOISE)
        else:
            hi = min(hi, NOISE)
        if lo > hi:
            raise ArithmeticError("Inconsistent sign sequence")
    a, c = bisect(bits[:7])
    coarse = interval(-c * PULSE - NOISE - error, -a * PULSE + NOISE + error)
    direct = interval(lo - a * PULSE - error, hi - a * PULSE + error)
    return direct.meet(coarse)


def decode(transcript, *, disturbance=0):
    """Accept just four sign sequences. The optional disturbance bounds one pair's state error."""
    if len(transcript) != 4 or len({len(row) for row in transcript}) != 1:
        raise ValueError("Expected four sign sequences of the same length")
    bits = [tuple(map(index, row)) for row in transcript]
    if not 7 <= len(bits[0]) <= 7 + STEPS or any(s not in (-1, 1) for row in bits for s in row):
        raise ValueError("Expected 7 to 231 sign bits per probe")
    if not 0 <= disturbance <= 2**-42:
        raise ValueError("Invalid disturbance")
    err = -floor(-Fraction(disturbance))
    g, b = interval(5 * SCALE // 4, 3 * SCALE // 2), interval(0, 5 * SCALE)
    items = dict(zip(PROBES, bits, strict=True))
    for n in range(1, 65):
        old = bounds(g), bounds(b)
        obs = {k: response(items[k], *old, err) for k in PROBES[2:]}
        gr, br = fit(obs, 1)
        g, b = g.meet(gr), b.meet(br)
        if old == (bounds(g), bounds(b)) or max(g.hi - g.lo, b.hi - b.lo) < Fraction(1, 1 << 75):
            break
    d, low = fit({k: response(items[k], bounds(g), bounds(b), err) for k in PROBES[:2]}, 0)
    s = (g / d).sqrt()
    eta = Interval(Fraction(0.35), Fraction(1))
    eta = eta.meet(b / ((point(1) + g) * s)).meet(low * s / (point(1) + d))
    return (d, g, eta), n
