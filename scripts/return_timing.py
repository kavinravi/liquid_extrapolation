"""Sensitivity to return timing, with noisy means kept as differences from a known response."""

import mpmath as mp
import numpy as np

from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json

SIGMA = 0.05
SEEDS = range(18201, 18217)


def required(d, j, middle):
    with mp.workdps(180):
        e = mp.mpf(2) ** -j
        r = mp.sqrt(1 - e**2)
        a = mp.pi * r / (4 if middle else 2)
        b = a * (1 + (-(e**2)) ** d)
        gap = r * (mp.sin(b) - mp.sin(a) - e * (mp.cos(b) - mp.cos(a)))
        z = mp.sqrt(2) * mp.erfinv(mp.mpf("0.8"))
        n = int(mp.ceil((z / (10 * gap)) ** 2))
        return float(gap), n


def signal(d, j, middle):
    e = 2.0**-j
    r = np.sqrt(1 - e**2)
    a = np.pi * r / (4 if middle else 2)
    # Keep the small angle from the extremum accurate as e tends to zero.
    gap = np.pi / 2 - a if middle else (np.pi / 2) * e**2 / (1 + r)
    return r * np.sqrt(1 + e**2), gap + np.arctan(e), a * (-(e**2)) ** d


def shift(params, value):
    amplitude, angle, slope = params
    b = 0.5 * slope * value
    return 2 * amplitude * np.sin(b) * np.sin(angle - b)


def invert(params, delta):
    amplitude, angle, slope = params
    gap = shift(params, 1)
    v = np.clip(delta, min(0, gap), max(0, gap)) / amplitude
    # Rationalize the half-angle formula before subtracting almost equal sines.
    c = np.sin(angle)
    t = v / (c + np.sqrt(c * c - v * (2 * np.cos(angle) + v)))
    return np.clip(2 * np.arctan(t) / slope, 0, 1)


def run():
    raw = ROOT / "results/local/return_timing/raw"
    dest = OUT / "return_timing"
    raw.mkdir(parents=True)
    dest.mkdir()
    rngs = [np.random.default_rng(seed) for seed in SEEDS]
    truth = np.stack([rng.uniform(size=2048) for rng in rngs])
    noise = np.stack([rng.normal(size=2048) for rng in rngs])
    files = {}
    rows = []
    for d in (1, 2, 3):
        test = signal(d, 1, False)
        target = shift(test, truth)
        for j in range(1, 15):
            data = dict(truth=truth, noise=noise, target=target)
            for middle, read in [(False, "end"), (True, "mid")]:
                params = signal(d, j, middle)
                gap, n = required(d, j, middle)
                assert abs(shift(params, 1) / gap - 1) < 1e-11
                for power in range(-6, 7, 3):
                    N = (n + (1 << -power) - 1) >> -power if power < 0 else n << power
                    delta = shift(params, truth) + (SIGMA / np.sqrt(float(N))) * noise
                    fitted = invert(params, delta)
                    err = shift(test, fitted) - target
                    assert np.isfinite(err).all()
                    key = f"{read}_{power}_"
                    for k, x in [("delta", delta), ("fit", fitted), ("error", err)]:
                        data[key + k] = x
                    risk = ((truth - fitted) ** 2).mean(1)
                    mse = (err**2).mean(1)
                    rows.append(
                        dict(
                            d=d,
                            j=j,
                            read=read,
                            gap=gap,
                            required=n,
                            power=power,
                            labels=N,
                            risk=risk.mean(),
                            risk_se=risk.std(ddof=1) / 4,
                            mse=mse.mean(),
                            mse_se=mse.std(ddof=1) / 4,
                        )
                    )
            path = raw / f"{d}_{j}.npz"
            np.savez_compressed(path, **data)
            files["raw/" + path.name] = file_hash(path)
        print(d, flush=True)
    write_csv(dest / "summary.csv", rows)
    files["summary.csv"] = file_hash(dest / "summary.csv")
    sources = {
        p: file_hash(ROOT / p) for p in ("scripts/return_timing.py", "notes/return_timing_test.md")
    }
    write_json(dest / "manifest.json", dict(files=files, sources=sources))


if __name__ == "__main__":
    run()
