"""Fourier shear training from noisy positions, with exact velocity and state scoring."""

import csv
import time

import numpy as np

from harness.storage import require
from scripts.flow_rates import GOLD, NAME, OUT, schedules

BUDGETS = (768, 6144, 49152)
MODES = np.arange(1, 17)
GRID = np.arange(35) / 35
LAWS = ("state", "velocity", "mixed")
TAU = 2 * np.pi


def features(z):
    return (np.sqrt(2) * np.stack((z.real, z.imag), axis=-1)).reshape(*z.shape[:-1], -1)


def basis(x):
    return np.exp(1j * TAU * np.asarray(x)[..., None] * MODES)


def durations(n, name, q, m):
    if name == "uniform":
        return 1 + (np.arange(n) + 0.5) / n
    if name == "golden":
        return np.full(n, 1 + GOLD)
    if name == "quarters":
        return 1 + np.repeat(np.arange(1, 4) / 4, n // 3)
    return 1 + np.repeat(1.0 / q ** np.arange(1, m + 1), n // m)


def queries():
    phases = basis(GRID)
    field = features(phases[:, None, :] * (phases[None, :, :] - 1))
    speed = features(1j * TAU * MODES * phases)
    return field.reshape(-1, field.shape[-1]), speed


def settings():
    source = OUT / NAME / "optimal.csv"
    with source.open() as f:
        rows = [r for r in csv.DictReader(f) if int(r["s"]) == 2 and int(r["n"]) in BUDGETS]
    index = {(int(r["n"]), r["design"], r["objective"]): r for r in rows}
    require(len(index) == len(rows) == 60, "Missing cutoffs")
    return index


def draw(seed, n):
    rng = np.random.default_rng([43013, seed, n])
    x, noise = rng.random(n), rng.standard_normal(n)
    phase = TAU * rng.random(len(MODES))
    waves = (
        np.eye(16)[:, :, None]
        * np.stack((np.cos(phase), np.sin(phase)), axis=1)
        / MODES[:, None] ** 2
    )
    pair = rng.standard_normal((16, 2))
    mixed = pair / np.linalg.norm(pair) / MODES[:, None] ** 2
    return x, noise, phase, waves, mixed


def fit(M, response, y, cuts, check=False):
    gram = M.T @ M
    rhs = M.T @ y
    require(np.isfinite(gram).all() and np.isfinite(rhs).all(), "Nonfinite data")
    estimates = []
    details = []
    for method, count in [(m, k) for m in ("moment", "ols") for k in cuts] + [("ridge", 16)]:
        p = 2 * count
        started = time.perf_counter()
        if method == "moment":
            eig = np.repeat(response[:count], 2)
            require(min(eig) > 0, "Blind column")
            w = rhs[:p] / eig[:, None]
            cond = max(eig) / min(eig)
        else:
            reg = gram[:p, :p]
            if method == "ridge":
                reg = reg + np.diag(np.repeat(32.0 * MODES**4, 2))
            cond = np.linalg.cond(reg)
            w = np.linalg.solve(reg, rhs[:p])
            np.testing.assert_allclose(reg @ w, rhs[:p], atol=1e-7, rtol=1e-10)
            if check and method == "ols":
                expected = np.linalg.lstsq(M[:, :p], y, rcond=None)[0]
                np.testing.assert_allclose(w, expected, rtol=1e-10, atol=1e-11)
        estimates.append(np.pad(w, ((0, 32 - p), (0, 0))).T)
        details.append(
            dict(
                method=method,
                cut=count,
                condition=cond,
                solve_seconds=time.perf_counter() - started,
            )
        )
    return np.array(estimates), details


def score(coef, truth, Q, raw, tag):
    risk = []
    shape = coef.shape[:-1]
    diff = (coef - truth).reshape(*shape, -1, 2) ** 2
    for key, M, r, weight in zip(("position", "speed"), Q, (2, TAU**2), (1, MODES**2), strict=True):
        target = truth @ M.T
        prediction = coef @ M.T
        error = np.mean((prediction - target) ** 2, axis=-1) / r
        np.testing.assert_allclose(
            error, np.sum(diff.sum(-1) * weight, axis=-1), rtol=1e-10, atol=1e-15
        )
        raw[tag + key] = prediction
        raw[tag + "true_" + key] = target
        risk.append(error)
    return risk


def experiment(seed, index, check=False):
    Q = queries()
    rows, raw = [], {}
    for n in BUDGETS:
        x, noise, phase, waves, mixed = draw(seed, n)
        raw[f"input_{n}"] = np.stack([x, noise])
        raw[f"phase_{n}"] = phase
        start = basis(x)
        for name, q, m in schedules(n, 2, "labels"):
            tag = f"{name}_{n}_"
            setting = [index[n, name, key] for key in LAWS[:2]]
            cuts = [int(v["cut"]) for v in setting]
            indices = [int(v[key + "_mode"]) for v, key in zip(setting, LAWS[:2], strict=True)]
            truth = np.stack([waves[indices[0] - 1], waves[indices[1] - 1], mixed]).reshape(3, -1)
            h = durations(n, name, q, m)
            phase_diff = (h[:, None] - 1) * MODES
            phase_diff -= np.rint(phase_diff)
            phase_diff[abs(phase_diff) < 1e-13] = 0
            b = np.expm1(1j * TAU * phase_diff)
            M = features(start * b)
            clean = M @ truth.T
            if check:
                direct = (features(basis(x + h)) - features(start)) @ truth.T
                np.testing.assert_allclose(clean, direct, atol=2e-14, rtol=1e-11)
            y = clean + noise[:, None]
            coef, detail = fit(M, np.sum(abs(b) ** 2, axis=0), y, cuts, check)
            states, speed = score(coef, truth, Q, raw, tag)
            raw.update({tag + "h": h, tag + "y": y, tag + "truth": truth, tag + "coef": coef})
            for i, d in enumerate(detail):
                for j, law in enumerate(LAWS):
                    rule = LAWS[i % 2] if i < 4 else "prior"
                    rows.append(
                        dict(
                            seed=seed,
                            n=n,
                            design=name,
                            law=law,
                            mode=(indices + [0])[j],
                            cutoff_rule=rule,
                            state=states[i, j],
                            velocity=speed[i, j],
                            **d,
                        )
                    )
    require(
        len(rows) == 450 and np.isfinite([v["condition"] for v in rows]).all(), "Missing outcomes"
    )
    return rows, raw
