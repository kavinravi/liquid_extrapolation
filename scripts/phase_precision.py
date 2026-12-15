"""From noisy one-hold observations to a long phase forecast. Release has no measured state."""

import math

import numpy as np

from harness.storage import require
from phase import OMEGA, SLOPE
from scripts.compare import write_csv
from scripts.phase_rank import A, B
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json

RATE = OMEGA + SLOPE * A
TIMES = 2 ** np.arange(31, dtype=np.int64)
N = 2 ** np.arange(3, 12, dtype=np.int64)
SIGMA = (0.0, 0.003, 0.03)
METHODS = ("linear_spline", "slope", "cubic", "endpoint")


def average(e, f, g, t):
    """Exact time average of squared error between two waves from the same release."""
    a = (f + g) * t
    b = (f - g) * t
    c = -2 * np.arccos(np.sqrt(e))
    # 1 - sinc(b) and a centered second difference in the integrated carrier.
    u = b * b
    main = np.where(
        abs(b) < 0.01,
        u * (1 / 6 - u * (1 / 120 - u * (1 / 5040 - u / 362880))),
        1 - np.sinc(b / np.pi),
    )
    s = np.sin(a + c)
    correction = (
        -2 * a * s * np.sin(b / 2) ** 2 - b * np.cos(a + c) * np.sin(b) + u * (s - np.sin(c)) / a
    ) / (a * a - u)
    return e * (main + correction)


def horizon(e, f, g, scale=1.0):
    """Report time and error for every fitted rate vector in a batch."""
    g = np.atleast_2d(g)
    losses = scale * average(e, f, g[:, None, :], TIMES[None, :, None])
    require(np.isfinite(losses).all() and losses.min() >= -1e-15, "Invalid integrated MSE")
    exceeds = losses.mean(-1) > 0.01
    index = exceeds.argmax(-1)
    right = TIMES[index].astype(float)
    left = np.where(index == 0, 0.0, right / 2)
    for _ in range(28):
        mid = (left + right) / 2
        above = scale * average(e, f, g, mid[:, None]).mean(-1) > 0.01
        right = np.where(above, mid, right)
        left = np.where(above, left, mid)
    return losses, np.where(exceeds.any(-1), right, np.inf)


def design(n, sigma, gap):
    m = n if not sigma else min(n, max(2, math.ceil((n / sigma**2) ** 0.2)))
    if gap:
        if m < 4:
            raise ValueError("Need two endpoints on both sides")
        nodes = np.r_[np.linspace(A, 0.375, m // 2), np.linspace(0.625, B, m - m // 2)]
    else:
        nodes = np.linspace(A, B, m)
    return nodes, np.arange(n) % m


def laws(seed, n, m):
    rng = np.random.default_rng([19021113, seed])
    slope = rng.uniform(1.1, 1.9)
    speed = rng.uniform(1.35, 1.65)
    angles = rng.uniform(-np.pi, np.pi, 2)
    step = (B - A) / (m - 1)
    signs = np.random.default_rng([19021114, seed, n, m]).choice([-1.0, 1.0], m - 1)

    def smooth(p):
        v = RATE + speed * (p - A)
        for j, (a, phi) in enumerate(zip([0.04, 0.012], angles, strict=True), 1):
            v = v + a * (np.sin(2 * np.pi * j * (p - A) / (B - A) + phi) - np.sin(phi))
        return v

    def between(p):
        u = (p - A) / step
        i = np.minimum(m - 2, np.floor(u).astype(int))
        return OMEGA + SLOPE * p + 0.75 * step**2 * signs[i] * np.sin(np.pi * (u - i)) ** 4

    def missing(p, sign):
        wave = np.where((p > 0.375) & (p < 0.625), np.sin(4 * np.pi * (p - 0.375)) ** 4, 0)
        return OMEGA + SLOPE * p + sign * 0.05 * wave

    return {
        "line": lambda p: RATE + slope * (p - A),
        "smooth": smooth,
        "between": between,
        "plus": lambda p: missing(p, 1),
        "minus": lambda p: missing(p, -1),
    }


def invert(p, position):
    return np.arccos(np.clip(1 - position / np.sqrt(p), np.cos(2.2), np.cos(1.0)))


def estimate(nodes, idx, y, end, e):
    means = np.bincount(idx, weights=y) / np.bincount(idx)
    rates = invert(nodes, means)

    def fit(deg):
        def x(p):
            return ((p - A) / (B - A))[:, None] ** np.arange(1, deg + 1)

        w = np.linalg.lstsq(x(nodes), rates - RATE, rcond=None)[0]
        return RATE + x(e) @ w

    preds = np.stack(
        [
            np.interp(e, nodes, rates),
            fit(1),
            fit(3),
            RATE + (e - A) / (B - A) * (invert(B, end.mean()) - RATE),
        ]
    )
    return np.clip(preds, 1, 2.2), rates


def experiment(seed, n, sigma, e, raw):
    nodes, idx = design(n, sigma, False)
    m = len(nodes)
    rng = np.random.default_rng([19021115, seed, n])
    noise = sigma * rng.standard_normal(n)
    tag = f"n{n}_s{int(sigma * 1000)}_"
    first = None

    def score(law, name, risk, limit, error):
        return dict(
            seed=seed,
            n=int(n),
            sigma=sigma,
            nodes=m,
            law=law,
            method=name,
            frequency_rmse=error,
            horizon=limit if np.isfinite(limit) else None,
            censored=not np.isfinite(limit),
            **{f"mse_{t}": v for t, v in zip(TIMES, risk.mean(-1), strict=True)},
        )

    for law, f in laws(seed, n, m).items():
        if law == "plus":
            nodes, idx = design(n, sigma, True)
        x = nodes[idx]
        y = np.sqrt(x) * (1 - np.cos(f(x))) + noise
        end = np.sqrt(B) * (1 - np.cos(f(np.array([B]))[0])) + noise
        r = f(e)
        predictions, est = estimate(nodes, idx, y, end, e)
        if law == "plus":
            first = y, end, predictions, r
        loss, limits = horizon(e, r, predictions)
        raw[tag + law + "_dataset"] = np.stack((x, y, np.full_like(x, B), end))
        raw[tag + law + "_node"] = np.stack((nodes, est))
        raw[tag + law + "_rates"] = np.vstack((r, predictions))
        raw[tag + law + "_mse"] = loss
        for j, name in enumerate(METHODS):
            err = np.sqrt(np.mean((predictions[j] - r) ** 2))
            yield score(law, name, loss[j], limits[j], err)
        if law == "plus":
            above = loss
        if law == "minus":
            for equal, seen in zip(first[:-1], (y, end, predictions), strict=True):
                np.testing.assert_array_equal(equal, seen)
            both, bound = horizon(e, first[-1], r, scale=0.25)
            floor = both[0]
            require(np.all((above + loss) / 2 >= floor - 5e-14), "Exceeded ambiguity bound")
            raw[tag + "floor"] = floor
            yield score("pair", "floor", floor, bound[0], None)


def run():
    rawdir = ROOT / "results/local/phase_precision/raw"
    dest = OUT / "phase_precision"
    rawdir.mkdir(parents=True, exist_ok=False)
    rows, files = [], {}
    for seed in range(15401, 15433):
        energy = (
            A
            + (B - A) * (np.arange(256) + np.random.default_rng([19021116, seed]).random(256)) / 256
        )
        raw = {"energy": energy}
        for n in N:
            for sigma in SIGMA:
                rows.extend(experiment(seed, int(n), sigma, energy, raw))
        path = rawdir / f"{seed}.npz"
        with path.open("xb") as f:
            np.savez_compressed(f, **raw)
        files["raw/" + path.name] = file_hash(path)
        if seed % 4 == 0:
            print(seed, len(rows), flush=True)
    require(len(rows) == 32 * len(N) * len(SIGMA) * 21, "Incomplete grid")
    dest.mkdir()
    write_csv(dest / "scores.csv", rows)
    files["scores.csv"] = file_hash(dest / "scores.csv")
    sources = [
        "scripts/phase_precision.py",
        "scripts/phase_rank.py",
        "phase/__init__.py",
        "notes/phase_precision_test.md",
    ]
    write_json(
        dest / "manifest.json",
        dict(
            sources={p: file_hash(ROOT / p) for p in sources},
            methods=METHODS,
            files=files,
            numpy=np.__version__,
        ),
    )
    print(len(rows), "curves at", len(TIMES), "times")


if __name__ == "__main__":
    run()
