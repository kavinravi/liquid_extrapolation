"""Worst pooled forecast error when each pair's wiring may drift from a common axis."""

import numpy as np

from harness.storage import require
from scripts.compare import write_csv
from scripts.wiring_contrasts import FILE, NAMES, SEEDS, OUT, margins
from study.run import file_hash

TAU = 2 * np.pi
MODEL = "ridge_two_stage_both"


def polar(d):
    aa, ab, bb = np.asarray(d, dtype=float).T
    a = (aa + bb) / 2
    b = np.hypot((bb - aa) / 2, ab)
    m = np.arctan2(-ab, (bb - aa) / 2)
    return a, b, m


def value(parts, center, radius, gain):
    a, b, m = parts
    distance = abs((center - m + np.pi) % TAU - np.pi)
    q = a - b * np.cos(np.maximum(distance - radius, 0))
    return np.mean(np.minimum(q, gain**2 * q), axis=-1)


def minimum(parts, radius, gain, fixed=False):
    """Doubled angles. Each active arc contributes c + u cos(x) + v sin(x)."""
    a, b, m = parts
    require(0 <= radius <= np.pi and gain >= 1, "Invalid uncertainty")
    if fixed or radius == np.pi:
        x = -np.pi / 2
        return value(parts, x, radius, gain), x
    ratio = a / np.where(b == 0, 1, b)
    split = np.arccos(np.clip(ratio, -1, 1))
    width = np.minimum(
        radius + np.where(b == 0, np.where(a < 0, np.pi, 0), split), np.pi
    )
    left, right = m - radius, m + radius
    # Coincident endpoints must be bit-identical or a zero-width arc can wrap.
    end_positive = np.where(width == np.pi, m + np.pi, m - width)
    starts = np.stack([left, right, m + width, m + np.pi, end_positive], axis=1) % TAU

    def arc(location):
        return np.stack([a, -b * np.cos(location), -b * np.sin(location)], axis=1)

    base = np.zeros((len(a), 3))
    base[:, 0] = np.minimum(a - b, (a - b) * gain**2)
    rising, falling = arc(right), arc(left)
    coeffs = np.stack(
        [base, gain**2 * rising, rising, falling, gain**2 * falling], axis=1
    )
    # Start the sweep just before zero, when only arcs wrapping around are active.
    ends = np.roll(starts, -1, axis=1)
    initial = coeffs[starts > ends].sum(0)
    changes = (coeffs - np.roll(coeffs, 1, axis=1)).reshape(-1, 3)
    order = np.argsort(starts, axis=None)
    cuts = np.r_[0.0, starts.ravel()[order], TAU]
    c, u, v = (np.vstack([initial, changes[order]]).cumsum(0) / len(a)).T
    x = cuts[:-1]
    y = c + u * np.cos(x) + v * np.sin(x)
    pos = np.arctan2(-v, -u) % TAU
    internal = (x < pos) & (pos < cuts[1:])
    options = np.where(internal, c - np.hypot(u, v), y)
    options[cuts[1:] <= x] = np.inf
    i = options.argmin()
    at = pos[i] if internal[i] else x[i]
    direct = value(parts, at, radius, gain)
    require(
        np.isclose(direct, options[i], atol=2e-11, rtol=2e-11),
        "Inconsistent worst angle",
    )
    return direct, at


def bracket(d, gain, fixed):
    parts = polar(d)

    def measure(h):
        v, x = minimum(parts, np.deg2rad(h * 2), gain, fixed)
        return v, np.rad2deg(x / 2) % 180

    low, high = 0.0, 90.0
    start, _ = measure(low)
    end, _ = measure(high)
    if start <= 0:
        status = "fails_at_zero"
        high = 0.0
    elif end > 0:
        status = "full_circle"
        low = 90.0
    else:
        status = "limited"
        for _ in range(18):
            mid = (low + high) / 2
            if measure(mid)[0] > 0:
                low = mid
            else:
                high = mid
    vl, xl = measure(low)
    vh, xh = measure(high)
    require(
        high - low < 0.001 and (status != "limited" or vl > 0 >= vh), "Invalid bracket"
    )
    return dict(
        status=status,
        low=low,
        high=high,
        low_margin=vl,
        high_margin=vh,
        low_center=xl,
        high_center=xh,
        zero=start,
        full=end,
    )


def main():
    require(
        file_hash(FILE)
        == "72c9457843256bd833a72694b51a5a9ae99dc4c165276098da71106eef4cad2c",
        "Unexpected input matrices",
    )
    cases = []
    with np.load(FILE, allow_pickle=False) as f:
        model = f[MODEL]
        for name in f:
            if name == MODEL:
                continue
            ref = f[name]
            for i, t in enumerate(NAMES):
                proof = margins(model[i], ref[i])
                delta = (ref[i] - model[i]) / proof["scale"][:, None, None]
                for j, seed in enumerate(SEEDS):
                    for gain in (1, 2):
                        for fixed in (False, True):
                            q = bracket(delta[j], gain, fixed)
                            orig = proof["double" if gain == 2 else "variable"][j]
                            require(abs(q["full"] - orig) < 1e-10, "Incorrect end")
                            if gain == 1 and not fixed:
                                require(
                                    abs(q["zero"] - proof["common"][j]) < 1e-10,
                                    "Incorrect start",
                                )
                            cases.append(
                                dict(
                                    task=t,
                                    seed=seed,
                                    model=MODEL,
                                    control=name,
                                    gain=gain,
                                    center="difference" if fixed else "unknown",
                                    **q,
                                )
                            )
    require(len(cases) == 4 * 32 * 13 * 4, "Incomplete tolerance grid")
    out = OUT / "wiring_tolerance.csv"
    write_csv(out, cases)
    print(len(cases), file_hash(out))


if __name__ == "__main__":
    main()
