"""The same two-mode sensor after swapping the mode labels, using rational arithmetic."""

from collections import defaultdict
from fractions import Fraction
import json
from itertools import product

from harness.storage import require
from scripts.gain_probe import SCALE, decay, up
from scripts.sweep_summary import OUT

# Integer masses and rate numerators in fifths, with a zero denoting direct readout.
MASS = 12902
LEFT = (
    (2912, 2, 5, 18),
    (351, 2, 30, 0),
    (288, 2, 30, 18),
    (3276, 5, 2, 0),
    (756, 5, 18, 0),
    (405, 30, 2, 5),
    (819, 30, 18, 0),
    (4095, 30, 18, 5),
)
RIGHT = tuple((m, a1, a0, b) for m, a0, a1, b in LEFT)


def deficit(panel, modes):
    """Coefficient by exponent tuple for the deficit after a unit step from rest."""
    require(sum(m for m, *_ in panel) == MASS, "Wrong mass")
    result = defaultdict(Fraction)
    for m, a0, a1, b in panel:
        require(
            m > 0
            and 2 <= a0 <= 30
            and 2 <= a1 <= 30
            and (not b or 5 <= b <= 18)
            and b not in (a0, a1),
            "Unusable component",
        )
        first = ()
        last = {(): Fraction(1)}
        for mode in modes:
            a = (a0, a1)[mode]
            if b:
                c = Fraction(b, b - a)
                last = defaultdict(Fraction, {(*ix, b): w for ix, w in last.items()})
                last[(*first, a)] += c
                last[(*first, b)] -= c
            first += (a,)
        if not b:
            last = {first: Fraction(1)}
        for ix, w in last.items():
            result[ix] += m * w / MASS
    return {k: v for k, v in result.items() if v}


def reading(panel, modes):
    """All durations are 13/40. Outward rounding for signed exponential weights."""
    lo = hi = Fraction(0)
    for exponents, w in deficit(panel, modes).items():
        r, s = decay(13 * sum(exponents), 200)
        lo += w * (r if w > 0 else s)
        hi += w * (s if w > 0 else r)
    return SCALE - up(
        hi.numerator, hi.denominator
    ), SCALE - lo.numerator // lo.denominator


def proof():
    for modes in ((0,), (1,), (0, 1), (1, 0)):
        require(
            deficit(LEFT, modes) == deficit(RIGHT, modes),
            "Distinguishable before a return",
        )
    runs = {}
    for word in product((0, 1), repeat=3):
        high, low = reading(LEFT, word), reading(RIGHT, word)
        if word[0] == word[2] != word[1]:
            if word[0]:
                high, low = low, high
            require(
                high[0] - low[1] > 15911 * SCALE // 10**6
                and high[1] - low[0] < 15912 * SCALE // 10**6
                and high[0] - SCALE // 200 > 55 * SCALE // 100 > low[1] + SCALE // 200,
                "Wrong margin",
            )
        else:
            require(high == low, "Unequal before a return")
        runs["".join(map(str, word))] = [reading(LEFT, word), reading(RIGHT, word)]
    return dict(
        left=LEFT, right=RIGHT, mass=MASS, rate_denominator=5, scale=SCALE, runs=runs
    )


if __name__ == "__main__":
    data = proof()
    (OUT / "return_witness.json").write_text(json.dumps(data, indent=2) + "\n")
    print(data["runs"]["010"])
