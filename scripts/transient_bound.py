"""Integer verification of the four-probe transient forecast and its limits."""

from math import prod
import json

from harness.storage import require
from scripts.gain_probe import SCALE, mixture, step, up, proof as wiring
from scripts.sweep_summary import OUT

UNITS = 10**5
COMMANDS = (1000, 1000, -690, 365)
WEIGHTS = (0, 64250, 40846, 145541)
BIAS = 22782
TIMES = (13, 26, 39, 52, 96)  # denominator 40
DEVICES = {
    3: (
        ((89774, 1000, 1000), (10226, 4200, 3600)),
        ((343, 5000, 0), (64130, 400, 1000), (9092, 2200, 2200), (26435, 2400, 2200)),
    ),
    4: (
        ((36, 6000, 0), (77913, 1000, 1000), (22051, 3800, 3600)),
        ((48599, 400, 1000), (42123, 2000, 2000), (9278, 6000, 3600)),
    ),
}


def coefficients():
    changes = [v - u for v, u in zip(COMMANDS, (0, *COMMANDS[:-1]), strict=True)]
    terms = [sum(w * c for w, c in zip(WEIGHTS[i:], changes)) for i in range(4)]
    return (*terms, -1000 * UNITS)


def transient():
    # Residual for a positive device with exact readings. Affine gain correction cancels on a difference.
    coeff = coefficients()
    base = 1000 * UNITS
    limit = 0
    rates = (range(400, 6001, 20), (0, *range(1000, 3601, 20)))
    for a in rates[0]:
        for b in rates[1]:
            expr = BIAS * 1000 * SCALE
            lo = hi = expr
            for w, t in zip(coeff, TIMES, strict=True):
                p, q = step(a, b, t, 40)
                lo += w * (p if w > 0 else q)
                hi += w * (q if w > 0 else p)
            limit = max(limit, abs(lo), abs(hi))
    # Conditioning on the other stage bounds each pure second derivative by t squared.
    curvature = sum(abs(w) * t * t for w, t in zip(coeff, TIMES, strict=True))
    interp = up(SCALE * 2 * 20**2 * curvature, 8 * 1000**2 * 40**2 * base)
    noise = up(sum(map(abs, WEIGHTS)) * SCALE, UNITS * 200)
    grid = up(limit, base)
    result = grid + interp + noise
    require(1000 * result < 48 * SCALE, "Transient bound failed")
    return dict(
        points=prod(map(len, rates)),
        grid=grid,
        interpolation=interp,
        noise=noise,
        upper=result,
    )


def lower(n):
    # The linear interpolant has total variation equal to that of its knots.
    grid = 512
    a, b = DEVICES[n]

    def gap(t, d):
        lo, hi = mixture(a, t, d)
        low, high = mixture(b, t, d)
        return lo - high, hi - low

    points = [gap(13 * k, 40 * grid) for k in range(n * grid + 1)]
    tv = sum(max(q - x, y - p) for (x, y), (p, q) in zip(points, points[1:]))
    remainder = up((2 * n - 1) * 72 * 13**2 * SCALE, 8 * (40 * grid) ** 2)
    require(tv + remainder < SCALE // 100, "Distinguishable witness")
    error = gap(12, 5)[0] // 2
    require(error * 10000 > {3: 516, 4: 301}[n] * SCALE, "Insufficient separation")
    return dict(
        grid_intervals=n * grid,
        grid_variation=tv,
        interpolation=remainder,
        max_difference=tv + remainder,
        lower=error,
    )


def proof():
    original = wiring()
    require(
        original["threshold"] == 9 * SCALE // 100
        and original["noise"] == SCALE // 200
        and COMMANDS == (1000, 1000, -690, 365),
        "Wrong gain test",
    )
    return dict(
        scale=SCALE,
        command_units=1000,
        commands=COMMANDS,
        weight_units=UNITS,
        weights=WEIGHTS,
        bias=BIAS,
        three_unknown=original["gap_2_4"][0] // 2,
        three_positive=lower(3),
        four_positive=lower(4),
        four_unknown=transient(),
    )


if __name__ == "__main__":
    data = json.dumps(proof(), indent=2) + "\n"
    (OUT / "transient_bound.json").write_text(data)
    print(data, end="")
