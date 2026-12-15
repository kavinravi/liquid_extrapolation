"""Frequency growth on long held-out words and two explicit finite calibration bounds."""

from math import log, pi, sin
import numpy as np
from scipy.special import expit, ndtr

from scripts.compare import write_csv
from scripts.shear_calibration import NOISE, repeats
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json

ALPHA, TAU = 0.396212, 0.148905
SEEDS = range(18101, 18117)
LENGTHS = (16, 64, 256, 1024, 4096, 16384)


def frequencies(bits, lengths):
    x = np.full(len(bits), 0.5)
    scale = np.full_like(x, log(2))
    for j, bit in enumerate(bits.T, 1):
        factor = np.where(bit, 2 - x, 1 + x)
        scale += np.log(factor)
        x = np.where(bit, 1, x) / factor
        if j in lengths:
            pair = scale[:, None] + np.log(np.stack((x, 1 - x), axis=1))
            norm = 0.5 * np.logaddexp(2 * pair[:, 0], 2 * pair[:, 1])
            # q=k-(1,1). Sum(k)=exp(scale).
            correction = 2 * (np.exp(scale - 2 * norm) - np.exp(-2 * norm))
            yield j, pair, norm, norm + 0.5 * np.log1p(-correction)


def uniform(pair, b):
    z = pair - b * log(2)
    # shortcut: past this point the squared sinc factor is below 1e-23.
    a = np.sinc(np.exp(np.minimum(z, 26)))
    a[z > 26] = 0
    return 0.5 * (1 - np.prod(a, axis=1) ** 2)


def bounds(norm, L):
    a, b = 0, 1
    for _ in range(L):
        a, b = b, a + b
    r = repeats(L)
    maximum = (a + b - 1) ** 2 + (b - 1) ** 2
    lower = 0.5 * expit(2 * norm - log(8 * r * L) - log(maximum) + 2 * log(NOISE))
    angle = pi / 5
    tail = 2 * L * np.exp(-r * sin(angle) ** 2 / (2 * NOISE**2))
    factor = 2 * (angle / sin(angle)) ** 2 * NOISE**2 / (r * (L + 1))
    upper = np.minimum(0.5, 2 * tail + np.exp(np.minimum(0, log(factor) + 2 * (norm - log(a)))))
    return lower, upper


def run():
    raw = ROOT / "results/local/shear_scaling/raw"
    dest = OUT / "shear_scaling"
    raw.mkdir(parents=True)
    dest.mkdir()
    table = {}
    files = {}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        packed = rng.integers(256, size=(2048, max(LENGTHS) // 8), dtype=np.uint8)
        data = dict(reverse_words=packed)
        for m, pair, norm, qnorm in frequencies(np.unpackbits(packed, axis=1), set(LENGTHS)):
            data[f"pair_{m}"], data[f"norm_{m}"], data[f"q_{m}"] = pair, norm, qnorm
            for b in sorted(
                {
                    max(2, round((ALPHA * m + TAU * m**0.5 * c) / log(2)))
                    for c in np.arange(-3, 3.01, 0.25)
                }
            ):
                risk = data[f"bins_{m}_{b}"] = uniform(pair, b)
                c = (b * log(2) - ALPHA * m) / (TAU * m**0.5)
                table.setdefault((m, "bits", b), []).append((c, risk.mean(), risk.mean()))
            for L in sorted({round(m * j / 80) for j in range(56, 77)}):
                lo, hi = bounds(qnorm, L)
                assert np.all((0 <= lo) & (lo <= hi + 1e-13) & (hi <= 0.5))
                data[f"lower_{m}_{L}"], data[f"upper_{m}_{L}"] = lo, hi
                c = (
                    L * log((1 + 5**0.5) / 2)
                    + 0.5 * log(8 * repeats(L) * L)
                    - log(NOISE)
                    - ALPHA * m
                ) / (TAU * m**0.5)
                table.setdefault((m, "length", L), []).append((c, lo.mean(), hi.mean()))
            table.setdefault((m, "growth", 0), []).append((0, norm.mean() / m, norm.std() / m**0.5))
        path = raw / f"{seed}.npz"
        np.savez_compressed(path, **data)
        files["raw/" + path.name] = file_hash(path)
        print(seed, flush=True)
    rows = []
    for (m, kind, x), values in table.items():
        assert len(values) == len(SEEDS)
        c, lo, hi = np.array(values).T
        rows.append(
            dict(
                m=m,
                kind=kind,
                x=x,
                scale=c[0],
                limit=0.5 * ndtr(-c[0]) if kind != "growth" else None,
                low=lo.mean(),
                high=hi.mean(),
                low_se=lo.std(ddof=1) / 4,
                high_se=hi.std(ddof=1) / 4,
            )
        )
    write_csv(dest / "summary.csv", rows)
    files["summary.csv"] = file_hash(dest / "summary.csv")
    sources = {
        f: file_hash(ROOT / f)
        for f in [
            "scripts/shear_scaling.py",
            "scripts/shear_calibration.py",
            "notes/shear_scaling.md",
        ]
    }
    write_json(dest / "manifest.json", dict(files=files, sources=sources))


if __name__ == "__main__":
    run()
