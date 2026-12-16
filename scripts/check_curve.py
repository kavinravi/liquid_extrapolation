"""Verify the emitted program and forecasts independently of training and the LP solver."""

import json
import numpy as np

from harness.storage import require
from scripts.compare import write_csv
from scripts.four_bounds import RES, STEP, grid
from scripts.gain_probe import SCALE, step, up
from scripts.probe_curve import DEST, HOLD, UNITS

BASE = 1000 * UNITS
DEN = BASE * RES
NOISE = DEN // 200
SPANS = [325, 650, 975, 1300]


def projection(c, low, high, bias, times):
    """Enclose one scalar linear combination over all direct and cascade responses."""
    require(
        len(c) == len(times) and all(type(w) is int for w in [*c, bias]),
        "Noninteger coefficients",
    )
    require((sum(map(abs, c)) + abs(bias)) * RES < 2**63, "Unsafe products")
    positive = np.maximum(c, 0)
    negative = np.minimum(c, 0)
    left = (positive @ low + negative @ high) + bias * RES
    right = (positive @ high + negative @ low) + bias * RES
    curvature = sum(abs(w) * t**2 for w, t in zip(c, times, strict=True))
    error = up(2 * RES * STEP**2 * curvature, 8 * 1000**4)
    return int(left.min()), int(right.max()), error


def target_grid(rates, t):
    # Clear the 37k single-time values before advancing to the next knot.
    if t == 0:
        return np.zeros((2, len(rates)), dtype=np.int64)
    raw = np.array([step(a, b, t, 1000) for a, b in rates], dtype=np.int64)
    step.cache_clear()
    lo, hi = raw.T
    return lo // (SCALE // RES), -((-hi) // (SCALE // RES))


def validate(model):
    u, cut, times, weights = (
        model[k] for k in ("commands", "threshold", "times", "weights")
    )
    require(
        HOLD == 325
        and UNITS == 100000
        and DEN % 200 == SCALE % RES == 0
        and len(u) == 4
        and all(type(x) is int and abs(x) <= 1000 for x in u)
        and type(cut) is int
        and len(times) == len(weights)
        and times[0] == 0
        and times[-1] == 2400
        and all(type(t) is int for t in times)
        and all(a < b for a, b in zip(times, times[1:]))
        and all(len(w) == 5 and all(type(x) is int for x in w) for w in weights),
        "Invalid program, knots or scaling",
    )
    rates, low, high = grid()
    jumps = [v - w for v, w in zip(u, [0, *u[:-1]], strict=True)]
    c = [UNITS * x for x in jumps[::-1]]
    lo, hi, radius = projection(c, low[:4], high[:4], 0, SPANS)
    minimum, maximum = lo - radius, hi + radius
    threshold = cut * 1000 * RES
    margin = min(minimum - threshold, threshold - up(maximum - minimum, 2)) - NOISE
    require(margin > 0, "Gain test could fail")
    return dict(
        scale=DEN, positive_min=minimum, positive_max=maximum, margin=margin
    ), jumps


def verify(model):
    result, jumps = validate(model)
    rates, low, high = grid()
    lo, hi = low.copy(), high.copy()
    rows = []
    for t, (bias, *w) in zip(model["times"], model["weights"], strict=True):
        lo[-1], hi[-1] = target_grid(rates, t)
        c = [sum(a * b for a, b in zip(w[i:], jumps)) for i in range(4)]
        left, right, radius = projection([*c, -BASE], lo, hi, bias * 1000, [*SPANS, t])
        noise = 5 * RES * sum(map(abs, w))
        vertex = max(-left, right)
        upper = vertex + radius + noise
        temporal = interval = 0
        if rows:
            # True step curvature is at most 36. Predicted curve is linear here.
            temporal = up(DEN * 36 * (t - rows[-1]["tick"]) ** 2, 8 * 1000**2)
            interval = max(upper, rows[-1]["upper"]) + temporal
        rows.append(
            dict(
                tick=t,
                grid=vertex,
                rates=radius,
                noise=noise,
                upper=upper,
                temporal=temporal,
                interval=interval,
            )
        )
    result["worst"] = max(row["interval"] for row in rows)
    result["endpoint"] = rows[-1]["upper"]
    require(result["worst"] * 20 < DEN, "No guarantee at .05")
    return result, rows


if __name__ == "__main__":
    result, rows = verify(json.loads((DEST / "model.json").read_text()))
    (DEST / "certificate.json").write_text(json.dumps(result, indent=2) + "\n")
    write_csv(DEST / "bounds.csv", rows)
    print(result)
