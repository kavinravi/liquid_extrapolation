"""Integer enclosures for identifying ordinary versus differential sensor outputs."""

from functools import cache
import json

from harness.storage import require
from scripts.sweep_summary import OUT

SCALE = 10**12
GRID = 128
# Rates in thousandths, mixture masses in hundred-thousandths. Zero means direct.
P = ((92122, 400, 1000), (4732, 3490, 3600), (3146, 6000, 3600))
Q = ((97302, 2031, 1600), (2698, 6000, 0))


def up(a, b):
    return -(-a // b)


@cache
def decay(x, d):
    """Enclose exp(-x/d) via alternating partial sums and seven squarings."""
    require(0 <= x <= 128 * d and d > 0, "Argument outside series range")
    lo = hi = a = b = SCALE
    for k in range(1, 17):
        den = 128 * d * k
        a, b = a * x // den, up(b * x, den)
        if k % 2:
            lo -= b
            hi -= a
        else:
            if k < 16:
                lo += a
            hi += b
    require(0 <= lo <= hi, "Unexpected exponential range")
    for _ in range(7):
        lo, hi = lo * lo // SCALE, up(hi * hi, SCALE)
    return lo, hi


@cache
def step(a, b, t, d):
    """Unit step through one or two exponential filters, at rational time t/d."""
    if b and b < a:
        return step(b, a, t, d)
    x, h = a * t, d * 1000
    lo, hi = decay(x, h)
    if b == a:
        lo, hi = (h + x) * lo // h, up((h + x) * hi, h)
    elif b:
        r, s = decay(b * t, h)
        lo, hi = (b * lo - a * s) // (b - a), up(b * hi - a * r, b - a)
    return SCALE - hi, SCALE - lo


def mixture(components, t, d):
    require(sum(c for c, a, b in components) == 100000, "Invalid mixture")
    bounds = [(c, step(a, b, t, d)) for c, a, b in components]
    return sum(c * r[0] for c, r in bounds) // 100000, up(
        sum(c * r[1] for c, r in bounds), 100000
    )


def difference(t, d):
    low, high = mixture(P, t, d)
    r, s = mixture(Q, t, d)
    return (3 * low - s) // 2, up(3 * high - r, 2)


def variation():
    """Upper bound the absolute increments at every grid partition into <=3 holds."""
    points = [difference(13 * i, 40 * GRID) for i in range(3 * GRID + 1)]
    values = [0]
    bounds = []
    for n in range(1, 4):
        nxt = []
        for i, (lo, hi) in enumerate(points[: n * GRID + 1]):
            nxt.append(
                max(
                    values[j] + max(hi - points[j][0], points[j][1] - lo)
                    for j in range(max(0, i - GRID), min(i + 1, len(values)))
                )
            )
        values = nxt
        # Shared random rounding preserves the maximum step. Interpolation uses |H''|<=72.
        penalty = up((2 * n - 1) * 72 * 13**2 * SCALE, 8 * (40 * GRID) ** 2)
        bounds.append(
            dict(
                steps=n,
                grid=max(values),
                interpolation=penalty,
                upper=max(values) + penalty,
            )
        )
    require(bounds[-1]["upper"] < SCALE // 100, "Ambiguity certificate too loose")
    return bounds


def terminal(a, b):
    # Commands +1, +1, -.69, +.365. Weights are jump sizes in thousandths.
    return [step(a, b, 13 * k, 40) for k in (4, 2, 1)]


def cover(direct):
    """Monotone step envelopes over rectangles of continuous rates."""
    # The step through two independent exponentials increases in either rate.
    todo = [(400, 6000, 0, 0) if direct else (400, 6000, 1000, 3600)]
    leaves = 0
    lower, upper = SCALE, -SCALE
    while todo:
        a, A, b, B = todo.pop()
        p, q = terminal(a, b), terminal(A, B)
        lo = (1000 * p[0][0] - 1690 * q[1][1] + 1055 * p[2][0]) // 1000
        hi = up(1000 * q[0][1] - 1690 * p[1][0] + 1055 * q[2][1], 1000)
        if SCALE // 10 <= lo <= hi <= 26 * SCALE // 100:
            leaves += 1
            lower, upper = min(lower, lo), max(upper, hi)
        elif A - a >= B - b and A - a > 1:
            mid = (a + A) // 2
            todo.extend(((a, mid, b, B), (mid, A, b, B)))
        elif B - b > 1:
            mid = (b + B) // 2
            todo.extend(((a, A, b, mid), (a, A, mid, B)))
        else:
            raise ValueError(f"Unresolved rate range {a, A, b, B}")
    return dict(rectangles=leaves, lower=lower, upper=upper)


def proof():
    short = variation()
    direct, lag = cover(True), cover(False)
    lo = min(direct["lower"], lag["lower"])
    hi = max(direct["upper"], lag["upper"])
    noise = SCALE // 200
    threshold = 9 * SCALE // 100
    require(up(hi - lo, 2) + noise < threshold < lo - noise, "No decision margin")
    late = difference(20, 1)
    require(late[0] > 999 * SCALE // 1000, "Long answers too close")
    slow = step(400, 1000, 20, 1)
    require(SCALE - slow[0] < 6 * SCALE // 10000, "Long response not settled")
    return dict(
        scale=SCALE,
        noise=noise,
        threshold=threshold,
        short=short,
        direct=direct,
        lag=lag,
        half_difference_upper=up(hi - lo, 2),
        gap_2_4=difference(12, 5),
        gap_20=late,
        forecast_error_upper=SCALE - slow[0],
    )


if __name__ == "__main__":
    result = proof()
    text = json.dumps(result, indent=2) + "\n"
    (OUT / "gain_probe.json").write_text(text)
    print(text, end="")
