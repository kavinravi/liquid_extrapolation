"""Predict the noise and depth constants. Extend only the high-precision oracle tests."""

import json
import math

import mpmath as mp
import numpy as np

from harness.storage import require
from scripts.compare import write_csv
from scripts.phase_sensitivity import BETA, PROBES, leading, prefix
from scripts.phase_tradeoff import panel, ETA, ROWS, H, R, PI, mean, recover, POWER
from scripts.repair_boundary import coefficients
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json


def signal(probe):
    if probe < 2:
        return [mp.mpf(0)] * 4
    den = PROBES[probe][1]
    ga = mp.pi * mp.cos(mp.pi / den)
    p = [2 * mp.cos(2 * mp.pi / den)] + [mp.mpf(0)] * 4
    h = [mp.mpf(0)] * 4
    z, v = 2, 1
    for j in range(1, 800):
        c, s = mp.cos_sin((3 - 2 * (z + v)) * mp.pi / den)
        for r in range(1 if j % 2 else 2, 5, 2):
            a = ga * p[r - 1]
            p[r] += 2 * a * c
            h[r - 1] += mp.phi ** (2 - j) / mp.sqrt(5) * a * s
        if j % 2:
            v = (z + v) % den
        else:
            z = (z + v) % den
    return h


def limits():
    gain = R * np.sqrt(1 + H**2)
    deriv = 4 / (PI * R * np.sqrt(gain**2 - mean(BETA) ** 2))
    K = np.linalg.pinv(ROWS.astype(float)) * (2 * ETA**2 * deriv).astype(float)
    shift = np.eye(4) * 2 * ETA**2 * 1.0e-6
    check = (recover(mean(BETA) + shift) - recover(mean(BETA) - shift)).T / 2e-6
    np.testing.assert_allclose(K, check, atol=5e-11, rtol=0)
    np.testing.assert_allclose(
        np.array(signal(3), float), np.array(coefficients(4), float), rtol=1e-14, atol=0
    )
    tau = (np.arange(6) * 2 + 1) / 12
    noise = []
    depth = []
    for i, (k, _) in enumerate(PROBES):
        scale = float(mp.phi ** (-k) / 4)
        noise.append(scale * tau[:, None] ** 3 * (np.array(leading(i), float) @ K))
        depth.append(scale * tau[:, None] ** np.arange(3, 7) * np.array(signal(i), float))
    return np.array(noise), np.array(depth)


def oracle(n, probe, row):
    k, den = PROBES[probe]
    d, a = mp.mpf(row["d"]), mp.mpf(row["theta"])
    start, _, q, _ = prefix(probe, a, d)
    z, v = mp.expj(a + k * mp.pi / den), mp.expj(mp.pi / den)
    guess = []
    for j in range(n - k):
        guess.append((mp.sqrt(1 - q) * z, v, mp.mpc(0)))
        if j % 2:
            z *= v
        else:
            v *= z
    paths = [guess]
    values = []
    for _ in range(4):
        new = []
        x = list(start)
        u = [mp.mpc(1), mp.mpc(1)]
        for j, base in enumerate(paths[-1][: n - k]):
            h = j % 2
            i = 1 - h
            f = base[h]
            a = abs(f)
            c, s = mp.cos_sin(mp.pi / 4 * a * (1 + a * a))
            v = f / a
            x[i], x[2] = s * v * x[i] - c * x[2], c * x[i] + s * mp.conj(v) * x[2]
            t = u[i] * u[h] * x[h] * mp.conj(v)
            u[i] = t / abs(t)
            new.append((x[0] * u[0], x[1] * u[1], x[2]))
        paths.append(new)
        values.append(mp.re(new[-1][0] * new[-1][1]))
        assert abs(sum(abs(v) ** 2 for v in x) - 2) < mp.eps * 200 * n
    raw = np.array(
        [[[[str(t.real), str(t.imag)] for t in triple] for triple in history] for history in paths],
        dtype="S",
    )
    return np.array(values, float), raw


def rms(x, axis=None):
    return np.sqrt(np.mean(np.square(x), axis=axis))


def run():
    dest = OUT / "phase_constants"
    raw = ROOT / "results/local/phase_constants/raw"
    parent = ROOT / "results/local/phase_tradeoff"
    manifest = OUT / "phase_tradeoff/manifest.json"
    hashes = json.loads(manifest.read_text())["files"]

    def original(name, key="values"):
        path = parent / "raw" / (name + ".npz")
        require(file_hash(path) == hashes["raw/" + path.name], "Reference changed")
        with np.load(path) as f:
            return f[key]

    raw.mkdir(parents=True)
    dest.mkdir()
    with mp.workdps(94):
        design, repair = limits()
    Z = original("noise", "noise").reshape(-1, 4)
    statistical = Z @ design.reshape(-1, 4).T
    V = np.sqrt(np.mean(np.sum(design**2, axis=-1)))
    D = rms(repair, axis=(0, 1))
    D[0] = rms(np.sin(repair[..., 0]))
    np.savez_compressed(raw / "linear.npz", Z=Z, noise=design, repair=repair)
    grids = []
    rows = []
    data = []
    prev = None
    for n in (18, 24, 30, 36, 42, 54, 78, 114, 156):
        with mp.workdps(92 + math.ceil(n * 0.42)):
            e = float(mp.root(mp.phi**-n / 4, 3))
            values = np.empty((4, 6, 4))
            for probe in range(4):
                for row in panel(n, probe):
                    grids.append(row | dict(dps=mp.mp.dps))
                    i = row["i"]
                    values[probe, i], path = oracle(n, probe, row)
                    np.savez_compressed(raw / f"{n}-{probe}-{i}.npz", states=path)
        obs = rms(values, axis=(0, 1))
        gap = [""] * 4
        if n <= 36:
            prior = original(f"{n}-oracle-0")
            assert np.max(abs(prior[0])) < 1e-9
            gap = np.max(abs(values - prior[1:, 0].transpose(1, 2, 0)), axis=(0, 1))
            assert np.max(gap) < 1e-9
            for j in POWER:
                current = original(f"{n}-cross-{j}").reshape(5, len(Z), -1)
                for r in (0, 2, 3, 4):
                    estimate = statistical * 2 ** (-j / 2)
                    power = V**2 / 2**j
                    if r:
                        estimate += repair[..., r - 1].reshape(-1) * e ** (r - 1)
                        power += (D[r - 1] * e ** (r - 1)) ** 2
                    data.append(
                        dict(
                            n=n,
                            j=j,
                            rounds=r,
                            rmse=rms(current[r]),
                            limit=np.sqrt(power),
                            coupled=rms(estimate),
                            difference=rms(current[r] + estimate),
                        )
                    )
        for k in range(4):
            r = k + 1
            rows.append(
                dict(
                    n=n,
                    e=e,
                    rounds=r,
                    rmse=obs[k],
                    predicted=D[k] * e**k,
                    D=D[k],
                    V=V,
                    slope="" if prev is None else np.log(obs[k] / prev[1][k]) / np.log(e / prev[0]),
                    ratio=obs[k] / (D[k] * e**k),
                    log2N=2 * np.log2(V / (D[k] * e**k)) if k else "",
                    measured=next(
                        (
                            x["j"]
                            for x in data
                            if x["n"] == n and x["rounds"] == r and x["rmse"] <= np.sqrt(2) * obs[k]
                        ),
                        "",
                    )
                    if k
                    else "",
                    repeat=gap[k],
                )
            )
        prev = e, obs
        print(n, obs / (D * e ** np.arange(4)), flush=True)
    assert len(rows) == 36 and len(data) == 240 and len(grids) == 216
    for key, result in (("oracle", rows), ("inversion", data), ("inputs", grids)):
        write_csv(dest / (key + ".csv"), result)
    files = {"raw/" + p.name: file_hash(p) for p in raw.iterdir()}
    files.update({p.name: file_hash(p) for p in dest.iterdir()})
    paths = [
        "scripts/phase_constants.py",
        "scripts/phase_tradeoff.py",
        "scripts/phase_sensitivity.py",
        "scripts/repair_boundary.py",
        "notes/phase_constants_test.md",
        str(manifest.relative_to(ROOT)),
    ]
    write_json(
        dest / "manifest.json", dict(sources={p: file_hash(ROOT / p) for p in paths}, files=files)
    )


if __name__ == "__main__":
    run()
