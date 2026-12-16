"""Verify a minimax three-hold experiment for selecting a balanced 32-step order."""

from collections import defaultdict
from fractions import Fraction as F
from itertools import product
import json
from math import comb

from harness.storage import require
from scripts.return_witness import LEFT, RIGHT, SCALE, decay, deficit, reading, up
from scripts.sweep_summary import OUT

N = 16
P = "0" * 7 + "1" * 16 + "0" * 9
B = "01" * 8 + "10" * 8
POLICY = (
    (540, 550, B),
    (550, 565, "01010101010101011010101010101100"),
    (565, 590, "01010101010101011010101101010100"),
    (590, 650, "01010101010101011011010110110000"),
    (650, 1000, "00101011010101011011011101100000"),
)
RANGE = range(N + 1)
L, R = 557396592, 541484792
GAIN = F(229469, 10000)


def decision(report):
    """Return an order and its probability. Otherwise exchange zeros and ones."""
    index = (F(report) * 10**9 - R) / (L - R)
    offset = index - F(1, 2)
    if abs(offset) <= F(4, 100):
        return B, (1 + GAIN * offset) / 2
    label = min(1000, 500 + 1000 * abs(offset))
    order = next(w for _, hi, w in POLICY if label <= hi)
    return order if index > F(1, 2) else order.translate(str.maketrans("01", "10")), F(
        1
    )


def contrast():
    """Match the factored contrast and certify it increases with all three holds."""
    a, b = (deficit(d, (0, 1, 0)) for d in (LEFT, RIGHT))
    wanted = defaultdict(F)
    for x, y in (((2, 18), (5, 30)), ((5, 30), (2, 18))):
        for i, j, k in product(range(2), repeat=3):
            wanted[x[i], y[j], (5, 18)[k]] += (-1) ** (i + j + k) * F(378, 6451)
    for key in set(wanted) | set(a) | set(b):
        require(wanted[key] == b.get(key, 0) - a.get(key, 0), "Wrong contrast")
    for low, high in ((2, 18), (5, 30), (5, 18)):
        require(high * decay(13 * (high - low), 200)[0] > low * SCALE, "Not increasing")
    left, right = (reading(d, (0, 1, 0)) for d in (LEFT, RIGHT))
    radius = (
        F(SCALE, 200 * (left[1] - right[0])),
        F(SCALE, 200 * (left[0] - right[1])),
    )
    require(
        F(314232, 10**6) < radius[0] <= radius[1] < F(314233, 10**6), "Changed radius"
    )
    return left, right, radius


def table(panel):
    """Enclose each canonical step prediction at time 1.6. Times are in twentieths."""
    coeff = deficit(panel, (0, 1, 0))
    q = {}
    for i, j in product(RANGE, repeat=2):
        lo = hi = F(SCALE)
        for (a, c, b), v in coeff.items():
            lower, upper = decay(a * i + c * j + b * (2 * N - i - j), 100)
            lo -= v * (upper if v > 0 else lower)
            hi -= v * (lower if v > 0 else upper)
        q[i, j] = lo.numerator // lo.denominator, up(hi.numerator, hi.denominator)
    return q


def one_side(left, right, p, upper):
    """One-sided bounds for all action values, scaled by the mixture denominator."""

    def mix(i, j, k):
        return (
            p.numerator * left[i, j][k] + (p.denominator - p.numerator) * right[i, j][k]
        )

    initial = mix(N, N, upper)
    weights = {
        (i, j): mix(i, j, upper) - mix(i + 1, j, 1 - upper)
        for i in range(N)
        for j in RANGE
    }
    return initial, weights


def path(bounds, word):
    v, q = bounds
    require(
        word.count("0") == word.count("1") == N and len(word) == 2 * N,
        "Unbalanced order",
    )
    i = j = 0
    for bit in word:
        if bit == "1":
            j += 1
        else:
            v += q[i, j]
            i += 1
    return v


def optimize(bounds):
    """Two largest path bounds. Retain multiplicities to reject tied optima."""
    base, q = bounds
    values = {(0, 0): [(base, "")]}
    for i, j in product(RANGE, repeat=2):
        if not i + j:
            continue
        candidates = []
        if i:
            candidates.extend((v + q[i - 1, j], s + "0") for v, s in values[i - 1, j])
        if j:
            candidates.extend((v, s + "1") for v, s in values[i, j - 1])
        values[i, j] = sorted(candidates, reverse=True)[:2]
    return values[N, N]


def rounded(x):
    return [
        t.numerator // t.denominator if i == 0 else up(t.numerator, t.denominator)
        for i, t in enumerate(x)
    ]


def proof():
    probe_left, probe_right, d = contrast()
    a, b = map(table, (LEFT, RIGHT))
    half = F(1, 2)

    def value(s, p):
        return tuple(F(path(one_side(a, b, p, i), s), p.denominator) for i in (0, 1))

    # A unique best path throughout the upper end of the mixture interval.
    margins = []
    for p in (F(774, 1000), F(1)):
        (_, w), (runner, _) = optimize(one_side(a, b, p, 1))
        margin = value(P, p)[0] - F(runner, p.denominator)
        require(w == P and margin > 0, "Corner order changed")
        margins.append(rounded((margin,))[0])
    # At the midpoint, every path keeping the count imbalance <=1 is optimal.
    _, lo = one_side(a, b, half, 0)
    _, hi = one_side(a, b, half, 1)
    swaps = []
    for i, j in product(range(N), repeat=2):
        if i < j:
            swaps.append(lo[i, j] - hi[i, j + 1])
        if i > j:
            swaps.append(lo[i, j + 1] - hi[i, j])
    require(
        min(swaps) > 0
        and all(B[i : i + 2] in ("01", "10") for i in range(0, 2 * N, 2)),
        "Unverified midpoint optimum",
    )
    A = value(P, F(1))
    M = value(B, half)

    def slope(w):
        x, y = value(w, F(1)), value(w, F(0))
        return x[0] - y[1], x[1] - y[0]

    k = slope(P)
    m = slope(B)
    require(k[0] > 0 and k[1] * F(4, 100) < d[0] * m[0], "Impossible randomization")
    baseline = (A[0] - M[1], A[1] - M[0])
    risk = (baseline[0] - k[1] * (half - d[0]), baseline[1] - k[0] * (half - d[1]))
    require(
        risk[0] > F(3995, 10**6) * SCALE and risk[1] < F(3996, 10**6) * SCALE,
        "Wide risk bounds",
    )
    # Rounding either endpoint by <=1e-9 broadens the possible mixture interval.
    for v, box in ((L, probe_left), (R, probe_right)):
        require(max(abs(v * SCALE - x * 10**9) for x in box) <= SCALE, "Rounded probe")
    wide = F(5000001, L - R)
    require(d[1] <= wide < F(314233, 10**6) and GAIN * F(4, 100) < 1, "Radius changed")
    error = max(abs(k[0] - GAIN * m[1] * wide), abs(k[1] - GAIN * m[0] * wide))
    ceiling = risk[1] + k[1] * (wide - d[0]) + F(4, 100) * error
    require(ceiling < F(3996, 10**6) * SCALE, "Rounded rule failed")
    rows = []
    start = 540
    for low, high, w in POLICY:
        require(start == low < high, "Omitted report")
        start = high
        upper = []
        for p in (F(low, 1000) - wide, min(F(1), F(high, 1000) + wide)):
            best = optimize(one_side(a, b, p, 1))[0][0]
            upper.append(up(best - path(one_side(a, b, p, 0), w), p.denominator))
        require(max(upper) < risk[0], "Outer rule fails")
        rows.append(dict(low=low, high=high, order=w, left=upper[0], right=upper[1]))
    require(start == 1000, "Incomplete policy")
    return dict(
        scale=SCALE,
        balanced_orders=comb(2 * N, N),
        probe_left=probe_left,
        probe_right=probe_right,
        radius=rounded([v * SCALE for v in d]),
        extreme=P,
        center=B,
        extreme_value=rounded(A),
        center_value=rounded(M),
        extreme_slope=rounded(k),
        center_slope=rounded(m),
        extreme_margin=margins,
        swap_margin=min(swaps) // 2,
        no_return=rounded(baseline),
        three=rounded(risk),
        implemented_upper=up(ceiling.numerator, ceiling.denominator),
        outer=rows,
    )


if __name__ == "__main__":
    data = proof()
    (OUT / "return_orders.json").write_text(json.dumps(data, indent=2) + "\n")
    print("worst expected regret", data["no_return"], data["three"])
