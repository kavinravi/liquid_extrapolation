"""Bracket noise-averaged sign risk for the finite two-reading calibration panel."""

import numpy as np
from scipy.signal import oaconvolve
from scipy.special import ndtr

from harness.storage import require
from joint import LAWS, NOISE, device, population
from scripts.compare import write_csv
from scripts.joint_controls import SEEDS
from scripts.sweep_summary import OUT


def panel(seed, kind, n=512):
    """Use the same triples. Verify every original observation and endpoint."""
    shift = kind == "shift"
    rng = np.random.default_rng([970112 + shift, seed])
    u = rng.random((3, n))
    normal = rng.normal(scale=NOISE, size=(n, 2))
    ranges = (
        ((0.8, 1.1), (4.6, 5.4), (0.57, 0.67))
        if shift
        else ((1.1, 2), (2.8, 4.6), (0.43, 0.57))
    )
    p = [lo + (hi - lo) * x for (lo, hi), x in zip(ranges, u, strict=True)]
    observed, y = population(seed, n, kind)
    rows = []
    for i, law in enumerate(LAWS):
        (cf, f), (cs, s) = device(law, *p, kind == "novel")
        for j, (c, z) in enumerate(((cf, f), (cs, s))):
            for k, sign in enumerate((1, -1)):
                start = (4 * i + 2 * j + k) * n
                np.testing.assert_array_equal(y[start : start + n], sign * z)
                np.testing.assert_array_equal(
                    observed[start : start + n],
                    np.stack((c, sign * z[:, 1]), 1) + normal,
                )
        require((cf > cs).all() and np.array_equal(f[:, 1], s[:, 1]), "Pair changed")

        def project(q):
            return q[:, 1] + 16 * (q[:, 1] - q[:, 2])

        rows.append(np.stack([cs, cf, f[:, 1], project(s), project(f)], 1))
    return np.stack(rows)


def oracle(cs, cf, d):
    c = ndtr(-np.abs(cf - cs) / (2 * NOISE))
    w = ndtr(-d / NOISE)
    return dict(
        order=c.mean(),
        early=w.mean(),
        late=np.mean(c + w - 2 * c * w),
        either=np.mean(c + w - c * w),
    )


def bracket(cs, cf, d, r):
    """Approximate mean interpolation and binning, bounded on both observation axes."""
    require(
        cs.shape == cf.shape == d.shape
        and d.ndim == 1
        and d.size
        and np.isfinite([cs, cf, d]).all()
        and (d >= 0).all()
        and r >= 4,
        "Bad mixture",
    )
    step = NOISE / r
    c = np.concatenate([cs, cf, cs, cf])
    v = np.r_[d, d, -d, -d]
    signed = np.repeat([1.0, -1.0, -1.0, 1.0], len(d)) / len(v)
    x = (c - c.min()) / step
    y = (v - v.min()) / step
    require((x.max() + 2) * (y.max() + 2) < 24_000_000, "Too large")
    spread = np.zeros((int(x.max()) + 2, int(y.max()) + 2))
    i, j = x.astype(int), y.astype(int)
    for a in range(2):
        for b in range(2):
            np.add.at(
                spread,
                (i + a, j + b),
                signed * (1 - abs(x - i - a)) * (1 - abs(y - j - b)),
            )
    radius = 9 * r
    z = np.arange(-radius, radius + 1) / r
    kernel = ndtr(z + 0.5 / r) - ndtr(z - 0.5 / r)
    require(abs(kernel.sum() - 1) < 1e-12, "Lost Gaussian mass")
    signed_mass = oaconvolve(spread, kernel[:, None], axes=0)
    bins = oaconvolve(signed_mass, kernel[None, :], axes=1)
    require(abs(bins.sum()) < 1e-10, "Unbalanced labels")
    value = (1 - np.abs(bins).sum()) / 2
    # Rounding the latent means perturbs Bayes risk in either direction.
    # Binning the measured readings can only raise it.
    delta = 1 / (8 * r * r)
    return max(0.0, value - 3 * delta - 1e-9), min(0.5, value + delta + 1e-9)


def score(kind, law, x):
    cs, cf, d, stable, flip = x.T
    info = oracle(cs, cf, d)
    coarse = bracket(cs, cf, d, 8)
    lo, hi = bracket(cs, cf, d, 16)
    require(max(coarse[0], lo, info["late"]) <= min(coarse[1], hi), "Disjoint bounds")
    return dict(
        population=kind,
        law=law,
        triples=len(x),
        **info,
        lower=max(lo, info["late"]),
        upper=hi,
        coarse_lower=coarse[0],
        coarse_upper=coarse[1],
        projection_switch=np.mean((1 + np.sign(flip)) / 2),
        projection_stable=np.mean((1 - np.sign(stable)) / 2),
    )


def main():
    rows = []
    for kind in ("usual", "shift", "novel"):
        data = np.concatenate([panel(s, kind) for s in SEEDS], axis=1)
        for law, x in [*zip(LAWS, data, strict=True), ("pooled", data.reshape(-1, 5))]:
            row = score(kind, law, x)
            rows.append(row)
            print(
                kind,
                law,
                *[
                    round(row[k], 5)
                    for k in (
                        "early",
                        "late",
                        "lower",
                        "upper",
                        "projection_switch",
                        "projection_stable",
                    )
                ],
                flush=True,
            )
        require(
            rows[-1]["upper"] >= np.mean([r["lower"] for r in rows[-5:-1]]),
            "Hidden law improved the optimum",
        )
    write_csv(OUT / "joint_information.csv", rows)


if __name__ == "__main__":
    main()
