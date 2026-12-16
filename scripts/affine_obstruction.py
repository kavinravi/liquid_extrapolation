"""An affine forecaster cannot achieve the four-command guarantee on unknown wiring."""

from scripts.gain_probe import SCALE, mixture, up
from scripts.sweep_summary import OUT
import json
from harness.storage import require

P = ((91, 6000, 0), (81296, 400, 1000), (18613, 3200, 3200))
Q = ((87773, 1600, 1600), (12227, 6000, 3600))
SHARE = 69
GRID = 256


def diff(t, d):
    # P minus the barycenter of .31 Q and .69 (Q-P)/2.
    a, b = mixture(P, t, d)
    c, e = mixture(Q, t, d)
    x, y = 200 + SHARE, 200 - SHARE
    return (x * a - y * e) // 200, up(x * b - y * c, 200)


def proof():
    require(
        0 < SHARE < 100
        and all(
            c > 0 and 400 <= a <= 6000 and (b == 0 or 1000 <= b <= 3600)
            for c, a, b in P + Q
        ),
        "Invalid sensor family",
    )
    points = [diff(13 * i, 40 * GRID) for i in range(4 * GRID + 1)]
    variation = sum(max(q - x, y - p) for (x, y), (p, q) in zip(points, points[1:]))
    interpolation = up(7 * 72 * 13**2 * SCALE, 8 * (40 * GRID) ** 2)
    noise = SCALE // 200
    require(variation + interpolation < 2 * noise, "Barycenter too far from P")
    gap = diff(12, 5)
    bound = gap[0] // 2
    require(100000 * bound > 5859 * SCALE, "Affine lower bound failed")
    # A predictor with a common slope and a gain-dependent offset must change enough.
    threshold = SCALE // 20
    offsets = [
        (gap[0] - 2 * threshold) * 100 // SHARE,
        up((gap[1] + 2 * threshold) * 100, SHARE),
    ]
    return dict(
        scale=SCALE,
        share_percent=SHARE,
        grid_variation=variation,
        interpolation=interpolation,
        max_difference=variation + interpolation,
        forecast_gap=gap,
        affine_lower=bound,
        required_offset=offsets,
    )


if __name__ == "__main__":
    result = json.dumps(proof(), indent=2) + "\n"
    (OUT / "affine_obstruction.json").write_text(result)
    print(result, end="")
