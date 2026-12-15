"""Two indistinguishable calibration experiments and their different transport histories."""

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.sparse import csr_matrix

from pulses.systems import C, H
from scripts.compare import write_csv
from src.pilot import ROOT
from study.run import file_hash, write_json

OUT = ROOT / "results/local/hidden_band"


@dataclass(frozen=True)
class Band:
    center: float
    width: float
    alpha: float = 1 / 8

    def __post_init__(self):
        if not (
            0 < self.width <= 1 / 16
            and 0 <= self.alpha <= 1 / 8
            and 1 / 4 <= self.center - self.width / 2 < self.center + self.width / 2 <= 3 / 8
        ):
            raise ValueError("Band outside construction")

    def field(self, r):
        x = 2 * (r - self.center) / self.width
        psi = np.maximum(1 - x * x, 0) ** 3 * (1 - 9 * x * x)
        return 2 * r / (1 - 2 * r * self.alpha * self.width**2 * psi)

    def basis(self, r):
        x = 2 * (r - self.center) / self.width
        w = np.maximum(1 - x * x, 0)
        j = x * w**4
        return j, r * j + self.width * w**5 / 20

    def step(self, r, dt):
        base = r * np.exp(-2 * dt)
        if self.alpha == 0 or (np.isscalar(r) and r <= 0):
            return base, (r - base) / (2 * dt)
        a = self.alpha * self.width**3
        j, k = self.basis(r)
        end = base
        for _ in range(5):
            value, _ = self.basis(end)
            end = r * np.exp(-2 * dt + a * (value - j))
        _, m = self.basis(end)
        return end, (r - end + a * (m - k)) / (2 * dt)

    def pulses(self, u):
        z, mean = self.step(u, H)
        _, after = self.step(z - u, H)
        return 1 + C * np.stack([u - mean, -after], axis=1)


def hidden(k):
    u = np.linspace(-1, 1, 2 * k + 1)
    a = np.exp(-2 * H)
    endpoints = np.r_[u, a * u, (a - 1) * u, a * (a - 1) * u]
    edges = np.unique(endpoints.clip(0.25, 0.375))
    left, right = edges[np.diff(edges).argmax() :][:2]
    band = Band((left + right) / 2, (right - left) / 2)
    assert np.min(abs(band.center - endpoints)) > band.width / 2
    return u, band


def sparse(speed, dt):
    """Overlay both material meshes. Each subinterval belongs to one input/output pair."""
    n = len(speed)
    c = np.r_[np.longdouble(0), np.cumsum(speed.astype(np.longdouble) * dt)]
    if not (np.diff(c) > 0).all():
        raise ValueError("Expected increasing material coordinate")
    if c[-1] <= 1:
        return csr_matrix((n, n))
    edge = np.unique(np.r_[c[c < c[-1] - 1], (c - 1)[c > 1]])
    i = np.searchsorted(c - 1, edge[:-1], side="right") - 1
    j = np.searchsorted(c, edge[:-1], side="right") - 1
    return csr_matrix(((np.diff(edge) / dt).astype(float), (i, j)), shape=(n, n))


def simulate(band, periods):
    r = band.center
    dt = brentq(
        lambda s: periods * s * (2 - C * r * np.expm1(-2 * s)) - 1, 0, 1 / periods, xtol=1e-20
    )
    u = np.tile([r, -r * np.exp(-2 * dt)], 8 * periods)
    z = np.empty_like(u)
    v = np.empty_like(u)
    prev = 0.0
    for i, drive in enumerate(u):
        end, mean = band.step(drive - prev, dt)
        z[i] = prev = drive - end
        v[i] = 1 + C * (drive - mean)
    baseline = Band(r, band.width, 0)
    z0 = 0.0
    speed = []
    for drive in u[:2]:
        end, mean = baseline.step(drive - z0, dt)
        z0 = drive - end
        speed.append(1 + C * (drive - mean))
    assert abs(z0) < 1e-14 and abs(periods * dt * sum(speed) - 1) < 2e-12
    nominal = np.tile(speed, len(u) // 2)
    left = sparse(nominal, dt)
    right = sparse(v, dt)
    error = right - left
    squared = np.asarray(error.multiply(error).sum(1)).ravel()
    upper = np.asarray(abs(error).sum(1)).ravel()
    j = upper.argmax()
    signs = np.where(error.getrow(j).toarray().ravel() < 0, -1, 1).astype(np.int8)
    y0, y1 = left @ signs, right @ signs
    np.testing.assert_allclose(y1[j] - y0[j], upper[j], atol=2e-12)
    assert np.min((v - nominal)[len(u) // 2 :]) > 0
    assert np.max(abs(z[1::2])) < band.width / 10 and np.max(abs(z[::2])) < band.width / 10
    assert np.min(squared[len(u) // 2 :]) > 0
    risk = np.sqrt(squared.mean())
    row = dict(
        J=periods,
        duration=dt,
        tokens=len(u),
        horizon=len(u) * dt,
        rms_floor=risk / 2,
        max_floor=upper[j] / 2,
        witness_row=j,
        normalized=risk / 2 / min(1, band.width**2 / dt),
    )
    data = dict(
        u=u,
        z=z,
        dt=dt,
        speed=v,
        linear_speed=nominal,
        mse=squared,
        sup=upper,
        signs=signs,
        y0=y0,
        y1=y1,
    )
    return row, data


def run():
    raw = OUT / "raw"
    raw.mkdir(parents=True, exist_ok=False)
    results = []
    for k in [4, 8, 16, 32, 64]:
        u, band = hidden(k)
        measured = band.pulses(u)
        nominal = Band(band.center, band.width, 0).pulses(u)
        np.testing.assert_array_equal(measured, nominal)
        np.savez(raw / f"calibration_{k}.npz", u=u, linear=nominal, hidden=measured)
        for size in (8 / band.width, 32 / band.width, 1 / band.width**2):
            n = math.ceil(size)
            print(k, n, flush=True)
            row, data = simulate(band, n)
            np.savez_compressed(raw / f"stress_{k}_{n}.npz", **data)
            results.append(dict(pairs=len(u), center=band.center, width=band.width, **row))
    write_csv(OUT / "stress.csv", results)
    noise = []
    amps = np.linspace(-1, 1, 65537)
    nominal = Band(5 / 16, 1 / 16, 0).pulses(amps)
    np.savez_compressed(raw / "precision.npz", u=amps, linear=nominal)
    for k in range(4, 10):
        band = Band(5 / 16, 2.0**-k)
        y = band.pulses(amps)
        delta = abs(y - nominal).max()
        noise.append(dict(width=band.width, peak=delta, ratio=delta / band.width**3))
        np.savez_compressed(raw / f"precision_{k}.npz", hidden=y)
    write_csv(OUT / "precision.csv", noise)
    write_json(
        OUT / "manifest.json",
        dict(
            sources={
                s: file_hash(ROOT / s)
                for s in (
                    "scripts/hidden_band.py",
                    "pulses/systems.py",
                    "notes/band_check.md",
                    "notes/pulse_limit.md",
                )
            },
            files={
                str(p.relative_to(OUT)): file_hash(p) for p in sorted(OUT.rglob("*")) if p.is_file()
            },
        ),
    )


if __name__ == "__main__":
    run()
