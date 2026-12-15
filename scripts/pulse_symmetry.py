"""Noise experiments for the sign hidden by the last position of a two-pulse probe."""

import mpmath as mp
import numpy as np

from scripts.compare import write_csv
from scripts.return_timing import SIGMA
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json

T = np.pi / 2
SEEDS = range(20501, 20517)
MODES = {"mid": 4, "near": 8, "mismatch": 6, "local": 8, "blind": 8}


def exact_gap(d1, d2, advance, gamma):
    """Opposing pair, positive pulse first. The second pulse is last when gamma is nonzero."""
    h = mp.sin(d1 - d2)
    r = mp.cos(d1 - d2)
    a = mp.sin(d1 + d2) ** 2 / 2
    time = mp.pi / 2 - advance
    offset = time * r * (1 - gamma * mp.sin(d2) ** 2)
    return 2 * r * mp.sin(time * r * a / 2) * (mp.cos(offset) + h * mp.sin(offset))


def gaps(j):
    e = mp.mpf(2) ** -j
    d = mp.asin(e)
    label = (2 * mp.sqrt(2) * mp.erfinv(mp.mpf(".8")) / 20) ** 2
    binary, combined = [], []
    for name, advance, delta, gamma, order in [
        ("equal", 0, 0, 0, 0),
        ("local", 0, 0, 0.25, 4),
        ("mid", mp.pi / 4, 0, 0, 2),
        ("early1", e, 0, 0, 3),
        ("early2", e * e, 0, 0, 4),
        ("unequal", 0, d, 0, 3),
        ("unequal2", 0, e**2, 0, 4),
        ("unequal3", 0, e**3, 0, 5),
    ]:
        gap = abs(exact_gap(d, d - delta / 2, advance, gamma))
        if name == "equal":
            assert gap < mp.mpf("1e-100")
            gap = mp.mpf(0)
        binary.append(
            dict(
                j=j,
                mode=name,
                advance=str(advance),
                delta=str(delta),
                gamma=gamma,
                gap=str(gap),
                order=order,
                normalized=float(gap / e**order),
                labels=int(mp.ceil(label / gap**2)) if gap else "",
            )
        )
    end, mid = (exact_gap(d, d, b, 0.25) ** 2 for b in (0, mp.pi / 4))
    for power in (None, 6, 4, 2, 0):
        fraction = e**power if power is not None else 0
        information = (1 - fraction) * end + fraction * mid
        combined.append(
            dict(
                j=j,
                power="none" if power is None else power,
                fraction=str(fraction),
                end_squared=str(end),
                mid_squared=str(mid),
                information=str(information),
                ratio=float(information / end),
                threshold=str(label / information),
            )
        )
    return binary, combined


def signal(h, b, z):
    """Position minus the position at unit multiplier. z denotes one minus the multiplier."""
    t = T - b
    r = np.sqrt(1 - h * h)
    alpha = b + t * h * h / (1 + r)
    a = 0.5 * t * r * z
    return -2 * r * np.sin(a) * (np.sin(alpha + a) + h * np.cos(alpha + a))


def invert(fn, target, limit):
    lo, hi = -limit, limit
    positive = fn(hi) > fn(lo)
    for _ in range(52):
        mid = (lo + hi) * 0.5
        left = (fn(mid) < target) == positive
        lo, hi = np.where(left, mid, lo), np.where(left, hi, mid)
    return (lo + hi) * 0.5


def design(e, mode):
    d = np.arcsin(e)
    h = np.sin(2 * d)
    q = 2 * e**2 * (1 - e**2)
    if mode == "mismatch":
        small = np.sin(d / 2)
        mixed = (1 - np.cos(2 * d) * np.cos(d)) * 0.5
        vector = np.array([small**2, mixed, 0.0])
        return np.array([[h * h, q, 0.0], [h * h, q, e**2], vector, vector]), np.array(
            [h, -h, small, -small]
        )
    n = 3 if mode in ("mid", "near") else 4
    return np.array([[h * h, q, 0.0], [h * h, q, e**2], [0.0, q, 0.0], [0.0, q, e**2]])[
        :n
    ], np.array([h, -h, 0.0, 0.0])[:n]


def measure(e, mode, beta):
    matrix, h = design(e, mode)
    z = beta @ matrix.T
    if mode == "mid":
        return signal(h, np.pi / 4, z)
    end = signal(h, 0.0, z)
    if mode == "near":
        return np.concatenate((end, signal(h, e * e, z)), 1)
    return end


def solve(e, mode, y):
    matrix, h = design(e, mode)
    q = matrix[0, 1]
    if mode in ("mid", "near"):

        def fn(z):
            if mode == "mid":
                return signal(h, np.pi / 4, z)
            return signal(h, 0.0, z) - signal(h, e**2, z)

        target = y if mode == "mid" else y[:, :3] - y[:, 3:]
        z = invert(fn, target, matrix.sum(1))
        return np.clip(z @ np.linalg.inv(matrix).T, -1, 1)

    a, b = invert(lambda z: signal(h[:2], 0.0, z), y[:, :2], matrix[:2].sum(1)).T
    local = np.clip((b - a) / (e * e), -1.0, 1.0)
    u = a / q
    if mode == "mismatch":

        def diff(z):
            return signal(h[2], 0.0, z) - signal(h[3], 0.0, z)

        z = invert(diff, y[:, 2] - y[:, 3], matrix[2].sum())
        v = (z - h[2] ** 2 * u / 2) / (matrix[2, 1] - h[2] ** 2 / 2)
    elif mode == "local":
        local = np.where(local < 0, np.minimum(local, -0.25), np.maximum(local, 0.25))
        angle = T * e**2 * local
        v = (
            np.arcsin(np.clip((y[:, 2] - y[:, 3]) / (2 * np.sin(angle / 2)), -1, 1)) - angle / 2
        ) / (T * q)
    else:
        assert mode == "blind"
        local = np.zeros_like(a)
        u = (a + b) / (2 * q)
        v = 2 * np.arcsin(np.sqrt(np.clip(-(y[:, 2] + y[:, 3]) / 4, 0.0, 1.0))) / (T * q)
    v = np.clip(v, -1, 1)
    return np.stack((np.clip((u - v) / 2, -1, 1), v, local), 1)


def parameters(rng):
    u = rng.uniform(-0.5, 0.5, 256)
    v = rng.uniform(0.1, 0.8, 256)
    local = rng.uniform(0.25, 0.75, 256) * rng.choice([-1, 1], 256)
    params = np.stack([np.stack(((u - s * v) / 2, s * v, local), 1) for s in (1, -1)], 1)
    return params.reshape(-1, 3), rng.normal(size=(256, 6)).repeat(2, axis=0)


def forecast(beta):
    return np.sin(np.pi / 4 * (1 - 0.375 * beta[:, 1]))


def run():
    raw = ROOT / "results/local/pulse_symmetry/raw"
    dest = OUT / "pulse_symmetry"
    raw.mkdir(parents=True)
    dest.mkdir()
    binary, thresholds, scores = [], [], []
    with mp.workdps(130):
        for j in range(3, 33):
            a, b = gaps(j)
            binary.extend(a)
            thresholds.extend(b)
    truth, noise = map(
        np.concatenate, zip(*(parameters(np.random.default_rng(i)) for i in SEEDS), strict=True)
    )
    for j in (4, 6, 8, 10, 12):
        e = 2.0**-j
        for mode, p in MODES.items():
            beta = truth.copy()
            if mode == "blind":
                beta[:, 2] = 0
            y = measure(e, mode, beta)
            if mode == "blind":
                # Enforce the exact identity after checking both evaluations.
                np.testing.assert_allclose(y[::2], y[1::2], atol=1.0e-16, rtol=0)
                y[1::2] = y[::2]
            target = forecast(beta)
            center = target.reshape(-1, 2).mean(1).repeat(2)
            data = dict(truth=beta, noise=noise, mean=y, target=target, center=center)
            for c in (1, 100, 10000):
                n = (c * 2 ** (p * j) + 399) // 400
                noisy = y + SIGMA / n**0.5 * noise[:, : y.shape[1]]
                fit = solve(e, mode, noisy)
                estimate = forecast(fit)
                data.update({f"noisy_{c}": noisy, f"fit_{c}": fit, f"forecast_{c}": estimate})
                row = dict(j=j, mode=mode, constant=c, n=n, total=n * y.shape[1])
                err = np.column_stack((fit - beta, estimate - target, center - target))
                for name, column in zip(
                    ("state", "power", "local", "forecast", "paired_floor"), err.T, strict=True
                ):
                    blocks = column.reshape(16, -1)
                    mse = np.mean(blocks**2, 1)
                    scores.append(
                        row
                        | dict(
                            name=name,
                            mse=mse.mean(),
                            se=mse.std(ddof=1) / 4,
                            mae=np.abs(blocks).mean(),
                        )
                    )
                if mode == "blind":
                    np.testing.assert_array_equal(estimate[::2], estimate[1::2])
                    assert (
                        np.mean((estimate - target) ** 2)
                        >= np.mean((center - target) ** 2) - 1.0e-14
                    )
            np.savez_compressed(raw / f"{j}_{mode}.npz", **data)
    for name, table in (("binary", binary), ("fractions", thresholds), ("recovery", scores)):
        write_csv(dest / (name + ".csv"), table)
    hashes = {"raw/" + p.name: file_hash(p) for p in raw.iterdir()}
    hashes.update({p.name: file_hash(p) for p in dest.iterdir()})
    sources = {
        p: file_hash(ROOT / p)
        for p in (
            "scripts/pulse_symmetry.py",
            "scripts/return_timing.py",
            "notes/pulse_symmetry_test.md",
        )
    }
    write_json(dest / "manifest.json", dict(sources=sources, files=hashes))
    print(len(binary), "gaps", len(thresholds), "budgets", len(scores), "risks")


if __name__ == "__main__":
    run()
