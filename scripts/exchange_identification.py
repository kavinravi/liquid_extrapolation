"""Identify three power variables using input changes with the same terminal physical state."""

import numpy as np
from scipy.special import ndtri

from scripts.compare import write_csv
from scripts.return_timing import SIGMA, invert, shift
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json

J = (5, 6, 8, 10, 12, 16, 20, 24)
NAMES = ("state", "power", "local")


def design(j, k):
    if j < 5 or k < 2:
        raise ValueError("Use j >=5 and k>=2")
    e = 2.0**-j
    d = np.arcsin(e)
    length = k // 2
    if k < 4:
        n, m = 1, 0
        a = d * np.array([1.0, 1.0, 2.0])
        count = np.array([1, 1, 2])
        last = np.array([1, 0, 1])
    else:
        n = min(length // 2, int(0.1 / d))
        m = min(length - n, int(0.01 / (e * e)))
        a = np.full(3, n * d)
        count = np.array([n, n + 2 * m, n + 2 * m])
        last = np.array([0, 0, 1])
    q = -np.expm1(count * np.log1p(-2 * e * e)) / 2
    matrix = np.stack((np.sin(a) ** 2, q, last * e * e), axis=1)
    return n, m, a, matrix


def sensor(a, matrix, mid):
    t = np.pi / (4 if mid else 2)
    r, w = np.cos(a), np.sin(a)
    b = t * r
    alpha = np.arctan(w) + (np.pi / 2 - t) + t * w * w / (1 + r)
    amp = r * np.sqrt(1 + w * w)
    spread = matrix.sum(1)
    assert (alpha - b * spread > 0).all() and (alpha + b * spread < np.pi / 2).all()
    # Signal coordinates measured from the minimum feasible response in each row.
    return amp, alpha + b * spread, 2 * b * spread


def recover(sensor_params, matrix, delta):
    spread = matrix.sum(1)
    gain = np.stack(
        [invert((h, a, b), d) for h, a, b, d in zip(*sensor_params, delta.T, strict=True)], axis=1
    )
    return np.clip(((1 - 2 * gain) * spread) @ np.linalg.inv(matrix).T, -1, 1)


def geometry(j, p, mid):
    k = 2**p
    e = 2.0**-j
    n, m, a, matrix = design(j, k)
    amp, alpha, span = params = sensor(a, matrix, mid)
    b = span / (2 * matrix.sum(1))
    slope = amp * b * np.sin(alpha - span / 2)
    minimum = amp * b * np.sin(alpha - span)
    se = SIGMA * np.linalg.norm(np.linalg.inv(slope[:, None] * matrix), axis=1)
    scale = np.array([min(1, k * e) ** 2, min(1, k * e * e), e * e])
    signal = shift((amp, alpha - span / 2, b), -0.7 * matrix.T)
    gap = min(np.linalg.norm(r - signal[i - 1]) for i, r in enumerate(signal))
    u = 1 if mid else min(1, k * e)
    tags = dict(j=j, p=p, k=k, read="mid" if mid else "end")
    row = tags | dict(
        n=n,
        m=m,
        condition=np.linalg.cond(matrix / scale),
        low=minimum.min() / u,
        high=(amp * b * np.sin(alpha)).max() / u,
        gap=gap,
        gap_ratio=gap / (scale[1] * u),
        necessary=(2 * SIGMA * ndtri(0.9) / gap) ** 2,
        sufficient=(2 * SIGMA * ndtri(0.95) / gap) ** 2,
    )
    for i, name in enumerate(NAMES):
        row[name + "_scale"] = u * scale[i]
        row[name + "_se"] = se[i]
        for q in range(3):
            row[f"{name}_{q}"] = matrix[q, i]
            row[f"{name}_signal_{q}"] = signal[i, q]
    return row, tags, params, matrix, se


def run():
    raw = ROOT / "results/local/exchange_identification/raw"
    dest = OUT / "exchange_identification"
    raw.mkdir(parents=True)
    dest.mkdir()
    rngs = [np.random.default_rng(i) for i in range(19501, 19517)]
    truth = np.concatenate([r.uniform(-1, 1, (512, 3)) for r in rngs])
    noise = np.concatenate([r.normal(size=(512, 3)) for r in rngs])
    tables = []
    fits = []
    for j in J:
        for p in range(1, 2 * j + 3):
            for mid in (False, True):
                r, tags, params, matrix, se = geometry(j, p, mid)
                tables.append(r)
                if j not in (5, 8, 12) or p not in (1, 2, j // 2, j, 2 * j):
                    continue
                center = shift(params, (1 - truth @ matrix.T / matrix.sum(1)) / 2)
                data = dict(center=center, truth=truth, noise=noise)
                for name, sd in zip(NAMES, se, strict=True):
                    reps = int(np.ceil((sd / 0.1) ** 2))
                    noisy = center + noise * (SIGMA / float(reps) ** 0.5)
                    beta = recover(params, matrix, noisy)
                    data[name + "_noisy"] = noisy
                    data[name + "_fit"] = beta
                    risks = ((beta - truth) ** 2).reshape(16, -1, 3).mean(1)
                    for i, field in enumerate(NAMES):
                        scores = risks[:, i]
                        fits.append(
                            tags
                            | dict(
                                budget=name,
                                reps=reps,
                                parameter=field,
                                mse=scores.mean(),
                                se=scores.std(ddof=1) / 4,
                            )
                        )
                np.savez_compressed(raw / f"{j}_{p}_{int(mid)}.npz", **data)
    write_csv(dest / "summary.csv", tables)
    write_csv(dest / "recovery.csv", fits)
    files = {"raw/" + p.name: file_hash(p) for p in raw.iterdir()}
    files.update({p.name: file_hash(p) for p in dest.iterdir()})
    sources = {
        p: file_hash(ROOT / p)
        for p in (
            "scripts/exchange_identification.py",
            "scripts/return_timing.py",
            "notes/exchange_identification_test.md",
        )
    }
    write_json(dest / "manifest.json", dict(files=files, sources=sources))
    print(len(tables), "designs", len(fits), "risks")


if __name__ == "__main__":
    run()
