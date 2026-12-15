"""The off-center lower construction, including slow commands and fast saturation."""

import math

import numpy as np
from scipy.optimize import brentq

from pulses.systems import C
from scripts.compare import write_csv
from scripts.hidden_band import Band, hidden, sparse
from src.pilot import ROOT
from study.run import file_hash, write_json

OUT = ROOT / "results/local/graded_limit"


def velocities(band, u, dt):
    z = np.empty_like(u)
    v = np.empty_like(u)
    prev = 0.0
    for i, drive in enumerate(u):
        end, mean = band.step(drive - prev, dt)
        prev = z[i] = drive - end
        v[i] = 1 + C * (drive - mean)
    return z, v


def simulate(band, periods):
    r = band.center + band.width / 16
    if periods:
        dt = brentq(
            lambda t: periods * t * (2 - C * r * np.expm1(-2 * t)) - 1, 0, 1 / periods, xtol=1e-21
        )
        u = np.tile([r, -r * np.exp(-2 * dt)], 8 * periods)
    else:
        dt = 2.0
        u = np.array([r])
    z0, v0 = velocities(Band(band.center, band.width, 0), u[:2], dt)
    z, v = velocities(band, u, dt)
    if periods:
        assert abs(z0[-1]) < 1e-14 and abs(periods * dt * v0.sum() - 1) < 1e-12
        v0 = np.tile(v0, 8 * periods)
    assert np.min(v[len(u) // 2 :] - v0[len(u) // 2 :]) > 0 and np.min(z) > 0
    left, right = sparse(v0, dt), sparse(v, dt)
    err = right - left
    squared = np.asarray(err.multiply(err).sum(1)).ravel()
    upper = np.asarray(abs(err).sum(1)).ravel()
    row = int(upper.argmax())
    signs = np.where(err.getrow(row).toarray().ravel() < 0, -1, 1).astype(np.int8)
    y0, y1 = left @ signs, right @ signs
    np.testing.assert_allclose(y1[row] - y0[row], upper[row], atol=2e-12, rtol=0)
    assert squared[len(u) // 2 :].min() > 0
    rms = np.sqrt(squared.mean()) / 2
    rate = min(1, band.width**2 / dt, band.width**3 / dt**2)
    info = dict(
        J=periods,
        drive=r,
        width=band.width,
        dt=dt,
        tokens=len(u),
        horizon=len(u) * dt,
        rms_floor=rms,
        max_floor=upper[row] / 2,
        witness_row=row,
        rate=rate,
        ratio=rms / rate,
    )
    trace = dict(
        u=u,
        dt=dt,
        state=z,
        speed=v,
        linear_speed=v0,
        mse=squared,
        sup=upper,
        signs=signs,
        linear_output=y0,
        hidden_output=y1,
    )
    return info, trace


def run():
    raw = OUT / "raw"
    raw.mkdir(parents=True, exist_ok=False)
    rows = []
    for k in (4, 8, 16, 32, 64):
        amps, band = hidden(k)
        zero = Band(band.center, band.width, 0)
        base, different = zero.pulses(amps), band.pulses(amps)
        np.testing.assert_array_equal(base, different)
        np.savez(raw / f"probes_{k}.npz", amplitudes=amps, linear=base, hidden=different)
        levels = (1, 16, 128) if k <= 16 else (1,)
        counts = {0, *(2**i for i in range(11)), *(math.ceil(a / band.width**2) for a in levels)}
        for j in sorted(counts):
            print(k, j, flush=True)
            info, trace = simulate(band, j)
            rows.append(dict(pairs=len(amps), center=band.center, **info))
            np.savez_compressed(raw / f"{k}_{j}.npz", **trace)
            del trace
    write_csv(OUT / "scores.csv", rows)
    write_json(
        OUT / "manifest.json",
        dict(
            sources={
                p: file_hash(ROOT / p)
                for p in (
                    "scripts/graded_limit.py",
                    "scripts/hidden_band.py",
                    "pulses/systems.py",
                    "notes/graded_protocol.md",
                    "notes/graded_pulses.md",
                )
            },
            files={
                str(p.relative_to(OUT)): file_hash(p) for p in sorted(OUT.rglob("*")) if p.is_file()
            },
        ),
    )


if __name__ == "__main__":
    run()
