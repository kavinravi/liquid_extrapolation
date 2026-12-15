"""Noisy midpoint inversion followed by exact or fixed-depth inference on fixed probes."""

import mpmath as mp
import numpy as np

from scripts.compare import write_csv
from scripts.phase_sensitivity import BETA, PROBES, anchor, terminal
from scripts.repair_boundary import initial, trajectory, sensor
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json

SEEDS = range(20501, 20517)
POWER = range(4, 61, 4)
REAL = np.longdouble
PI = np.arccos(REAL(-1))
ETA = REAL(1) / 8
Q = 2 * ETA**2 * (1 - ETA**2)
ROWS = np.array([[0, Q, ETA**2], [0, Q, 0], [2 * Q, Q, 0], [2 * Q, Q, ETA**2]], dtype=REAL)
H = np.sqrt(2 * Q) * np.array([0, 0, 1, -1])
R = np.sqrt(1 - H**2)


def mean(beta):
    return (
        -R * np.sqrt(1 + H**2) * np.sin(PI / 4 * R * (1 - np.asarray(beta) @ ROWS.T) - np.arctan(H))
    )


def recover(labels):
    count = labels.shape[-1]
    if count not in (2, 4):
        raise ValueError("Expected two or four group means")
    h, r = H[:count], R[:count]
    y = np.clip(labels, mean([-1] * 3)[:count], mean([1] * 3)[:count])
    angle = np.arcsin(-y / (r * np.sqrt(1 + h**2))) + np.arctan(h)
    delta = 1 - 4 * angle / (PI * r)
    # The two binary indicators are centered orthogonal contrasts on Cross.
    if count == 4:
        b = (delta[..., 2] + delta[..., 3] - delta[..., 0] - delta[..., 1]) / (4 * Q)
        lag = (delta[..., 0] + delta[..., 3] - delta[..., 1] - delta[..., 2]) / (2 * ETA**2)
    else:
        b = np.zeros_like(delta[..., 0])
        lag = (delta[..., 0] - delta[..., 1]) / ETA**2
    q = (delta.mean(-1) - b * Q - lag * ETA**2 / 2) / Q
    return np.clip(np.stack((b, q, lag), -1), -1, 1)


def panel(n, probe):
    e = mp.root(mp.phi**-n / 4, 3)
    cases = []
    for i in range(6):
        d = e * (2 * i + 1) / 12
        theta, target, history = anchor(n, probe, d)
        cases.append(
            dict(
                n=n,
                probe=probe,
                i=i,
                e=str(e),
                d=str(d),
                theta=str(theta),
                target=str(target),
                residual=str(history[-1][1]),
                shoots=len(history),
            )
        )
    return cases


def unit(x):
    return x / np.sqrt(x.real * x.real + x.imag * x.imag)


def predict(n, probe, d, theta, beta):
    """Carry all five predictions across the tail. Row zero is nonlinear feedback."""
    k, den = PROBES[probe]
    alpha = PI / den
    v = np.exp(1j * alpha)
    z = np.exp(1j * theta)
    w = 0
    q = 0
    for j in range(k):
        c = d if j == 0 or probe >= 2 else 0
        s = np.sqrt(1 - c * c)
        z, w = s * v * z - c * w, c * z + s * v.conjugate() * w
        q = q + c * c * (1 - 2 * q)
    a = [np.exp(1j * (theta + k * alpha)), v]
    p = np.sqrt(1 - q)
    shape = (5, len(beta), len(d))
    state = [np.broadcast_to(t, shape) for t in [z, v]]
    aux = np.broadcast_to(w, shape)
    corr = [np.ones(shape, dtype=np.clongdouble) for _ in range(2)]
    b, h, lag = np.asarray(beta, dtype=REAL).T[..., None]
    for j in range(n - k):
        y = j % 2
        x = 1 - y
        f = np.empty_like(aux)
        f[0] = state[y][0]
        f[1] = a[y] if y else a[0] * p
        f[2:] = state[y][1:-1] * corr[y][1:-1]
        r2 = f.real * f.real + f.imag * f.imag
        r = np.sqrt(r2)
        up = f / r
        t = PI / 2 * r * (1 + b * (r2 - 1) - h * q * x - lag * c * c * (j == 0))
        cosine, sine = np.cos(t), np.sin(t)
        state[x], aux = (
            sine * up * state[x] - cosine * aux,
            cosine * state[x] + sine * up.conj() * aux,
        )
        corr[x] = unit(corr[x] * corr[y] * state[y] * up.conj())
        corr[x][0] = 1
        a[x] = unit(a[x] * a[y])
    value = (state[0] * state[1] * corr[0] * corr[1]).real
    assert np.isfinite(value).all() and np.max(abs(value)) <= 1 + 1e-14
    return value.astype(float)


def reference(n, probe, case, beta, out):
    d, theta = mp.mpf(case["d"]), mp.mpf(case["theta"])
    _, target = terminal(n, probe, d, theta, beta)
    gaps = [float(abs(target - out[0]))]
    if probe == 3:
        m = n - 2
        guess = initial(theta, d, m)
        for level in range(1, 5):
            guess, _ = trajectory(theta, d, m, guess, True)
            gaps.append(float(abs(sensor(guess[-1]) - out[level])))
    return gaps


def run():
    assert np.finfo(REAL).nmant >= 63
    raw = ROOT / "results/local/phase_tradeoff/raw"
    dest = OUT / "phase_tradeoff"
    raw.mkdir(parents=True)
    dest.mkdir()
    noise = np.stack([np.random.default_rng(i).normal(size=(16, 4)) for i in SEEDS])
    np.savez_compressed(raw / "noise.npz", noise=noise)
    all_fits = []
    for design, count in (("cross", 4), ("blind", 2)):
        for j in POWER:
            y = mean(BETA)[:count] + ETA**2 * noise[..., :count] * np.sqrt(REAL(count) / (1 << j))
            beta = recover(y).astype(float)
            np.savez_compressed(raw / f"{design}-{j}.npz", labels=y.astype(str), beta=beta)
            all_fits.append((design, j, beta.reshape(-1, 3)))
    rows = []
    grid = []
    checks = []
    for n in (18, 24, 30, 36):
        e = float(mp.root(mp.phi**-n / 4, 3))
        cases = [panel(n, p) for p in range(4)]
        grid.extend(row for g in cases for row in g)
        for design, j, beta in [("oracle", 0, np.array([BETA])), *all_fits]:
            paths = []
            for probe, g in enumerate(cases):
                d, theta = (np.array([t[key] for t in g], dtype=REAL) for key in ("d", "theta"))
                v = predict(n, probe, d, theta, beta)
                paths.append(v)
                if design == "oracle":
                    assert np.max(abs(v[0])) < 1e-9
                    for i in (0, 5):
                        gaps = reference(n, probe, g[i], BETA, v[:, 0, i])
                        for r, gap in enumerate(gaps):
                            checks.append(
                                dict(n=n, probe=probe, i=i, design=design, j=j, rounds=r, gap=gap)
                            )
                elif j in (4, 60):
                    _, y = terminal(n, probe, mp.mpf(g[-1]["d"]), mp.mpf(g[-1]["theta"]), beta[0])
                    checks.append(
                        dict(
                            n=n,
                            probe=probe,
                            i=5,
                            design=design,
                            j=j,
                            rounds=0,
                            gap=float(abs(y - v[0, 0, -1])),
                        )
                    )
            pred = np.stack(paths, axis=-2)
            np.savez_compressed(raw / f"{n}-{design}-{j}.npz", values=pred)
            for r, arr in enumerate(pred):
                square = (arr**2).mean(axis=(-1, -2))

                def score(seed, u):
                    return dict(n=n, e=e, design=design, j=j, rounds=r, seed=seed, rmse=np.sqrt(u))

                rows.append(score("all", square.mean()))
                if design != "oracle":
                    rows.extend(
                        score(seed, v)
                        for seed, v in zip(
                            SEEDS, square.reshape(len(SEEDS), -1).mean(1), strict=True
                        )
                    )
            print(n, design, j, *["%.5g" % np.sqrt((u * u).mean()) for u in pred], flush=True)
    assert max(t["gap"] for t in checks) < 1e-9
    assert len(grid) == 96 and len(rows) == 4 * 5 * (1 + 2 * len(POWER) * (1 + len(SEEDS)))
    write_csv(dest / "inputs.csv", grid)
    write_csv(dest / "checks.csv", checks)
    write_csv(dest / "scores.csv", rows)
    files = {"raw/" + p.name: file_hash(p) for p in raw.iterdir()}
    files.update({p.name: file_hash(p) for p in dest.iterdir()})
    paths = [
        "scripts/phase_tradeoff.py",
        "scripts/phase_sensitivity.py",
        "scripts/repair_boundary.py",
        "notes/phase_tradeoff_test.md",
    ]
    write_json(
        dest / "manifest.json",
        dict(
            sources={p: file_hash(ROOT / p) for p in paths},
            files=files,
            mp_dps=mp.mp.dps,
            mantissa=np.finfo(REAL).nmant + 1,
        ),
    )


if __name__ == "__main__":
    with mp.workdps(88):
        run()
