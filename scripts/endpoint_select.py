"""Score and select short maps using only independent late validation records."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from harness.storage import require
from scripts import endpoint_noisy as p
from scripts.endpoint_study import Archive
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash

SIZES = (128, 512, 2048, 8192, 32768)
SPLITS = np.array(sorted({d for m in SIZES for d in (m // 2, m)}))
FACTORS = (1, 2, 4)
SCORES = ("plug", "pair", "halves", "raw")
MAX_K = 32


def cutoff(m, t):
    return int(np.ceil(max(m ** (1 / 6.5), (m * t * t) ** (1 / 4.5))))


def adjust(delta):
    n = len(delta)
    slopes = 1 + n * (np.roll(delta, -1) - delta)
    clipped = np.clip(slopes, 0.25, 4.0)
    edge = np.r_[0.0, np.cumsum(clipped)]
    edge /= edge[-1]
    edge += delta.mean() - (edge[:-1] - np.arange(n) / n).mean()
    require(np.diff(edge).min() > 0, "Not invertible")
    return edge, np.mean(clipped != slopes)


def pullback(x, edge):
    offset = np.floor(x - edge[0])
    y = x - offset
    i = np.searchsorted(edge, y, side="right") - 1
    i = np.clip(i, 0, len(edge) - 2)
    rho = 1 / ((len(edge) - 1) * (edge[i + 1] - edge[i]))
    return offset + i / (len(edge) - 1) + (y - edge[i]) * rho, rho


def known(delta, kmax):
    require(2 * kmax < len(delta), "Known grid too small")
    return (
        np.fft.rfft(delta, norm="forward")[: kmax + 1]
        * np.sinc(np.arange(kmax + 1) / len(delta)) ** 2
    )


def statistics(x, r, y, b, t, edge):
    """Nested sums and diagonal terms for centered and uncentered measurements."""
    end = np.r_[0, SPLITS[:-1]]
    inv, rho = pullback(x, edge)
    base = p.window(r) * rho
    shifted = p.window(r - t)
    u, v = np.exp(-2j * np.pi * inv), np.exp(-2j * np.pi * x)
    a, d = base.astype(complex), shifted.astype(complex)
    labels = np.stack((y - b * r, y))
    square = labels**2
    sums = np.empty((2, len(SPLITS), MAX_K + 1), complex)
    diag = np.empty_like(sums.real)
    for k in range(MAX_K + 1):
        h = a - d
        sums[:, :, k] = np.add.reduceat(labels * h, end, axis=1)
        diag[:, :, k] = np.add.reduceat(square * (h.real**2 + h.imag**2), end, axis=1)
        a *= u
        d *= v
    return np.cumsum(sums, axis=1), np.cumsum(diag, axis=1)


def quadratic(constant, sums, diag, m):
    """Squared full mean, U statistic over unequal pairs, and half-sample inner product."""
    half, full = sums
    average = full / m
    left = constant + 2 * half / m
    right = constant + 2 * (full - half) / m
    plug = abs(constant + average) ** 2
    pair = plug - (diag / m - abs(average) ** 2) / (m - 1)
    return plug, pair, (left.conj() * right).real


def score(delta, x, r, y, b, t):
    edge, clipped = adjust(delta)
    proposal = edge[:-1] - np.arange(len(delta)) / len(delta)
    const = known(proposal, MAX_K)
    centered = const.copy()
    centered[0] -= b * t
    sums, diag = statistics(x, r, y, b, t, edge)
    scores = []
    for m in SIZES:
        j = np.searchsorted(SPLITS, m)
        require(SPLITS[j - 1] == m // 2, "Missing half sample")
        plug, pair, halves = quadratic(centered, sums[0, j - 1 : j + 1], diag[0, j], m)
        raw = quadratic(const, sums[1, j - 1 : j + 1], diag[1, j], m)[1]
        parts = np.column_stack((plug, pair, halves, raw))
        parts[1:] *= 2
        cuts = cutoff(m, t) * np.array(FACTORS)
        require(max(cuts) <= MAX_K, "Missing frequencies")
        scores.append(np.cumsum(parts, axis=0)[cuts])
    return proposal, clipped, sums, diag, np.stack(scores)


def choose(pred, x, r, y, b, t):
    """No query labels enter the selector."""
    result = zip(*(score(delta, x, r, y, b, t) for delta in pred), strict=True)
    adjusted, clipped, sums, diag, scores = map(np.stack, result)
    require(np.isfinite(scores).all(), "Invalid score")
    return dict(
        adjusted=adjusted,
        clipped=clipped,
        sums=sums,
        diag=diag,
        scores=scores,
        choice=scores.argmin(axis=0),
    )


def panel(archive, seed, j, folder, meta):
    tic = time.perf_counter()
    rng = np.random.default_rng([47641, seed, j])
    x = rng.random(SIZES[-1])
    r = 1 + rng.random(len(x))
    noise = rng.standard_normal(len(x))
    key = f"raw/{j}.npz"
    src = ROOT / "results/local" / folder / key
    require(file_hash(src) == meta["files"][key], "Changed candidates")
    raw = dict(x=x, r=r, noise=noise)
    rows = []
    with np.load(src) as bank:
        for f, field in enumerate(p.FIELDS):
            speed, H, params = p.system(seed, j, field)
            np.testing.assert_array_equal(bank[field + "_system"], np.r_[speed, params])
            clean, _ = p.motion(x, r, speed, H)
            raw[field] = clean
            for ni, s in enumerate(p.NOISE):
                y = clean + s * noise
                b = bank["b"][2 * f + ni]
                tag = f"{field}_{ni}_"
                raw[tag + "validation"] = y
                pred = bank[tag + "predictions"]
                for q, t in enumerate(bank["query"]):
                    result = choose(pred[q], x, r, y, b, t)
                    target = bank[field + "_target"][q]
                    mse = np.mean((result["adjusted"] - target) ** 2, axis=1)
                    original = np.mean((pred[q] - target) ** 2, axis=1)
                    require(np.isfinite(mse).all() and np.all(mse > 0), "Invalid losses")
                    oracle = mse.argmin()
                    result.update(mse=mse, original=original)
                    raw.update({f"{tag}{q}_{k}": v for k, v in result.items()})
                    for index, winner in np.ndenumerate(result["choice"]):
                        a, g, c = index
                        m = SIZES[a]
                        rows.append(
                            dict(
                                seed=seed,
                                n=2**j,
                                field=field,
                                noise=s,
                                q=q,
                                t=t,
                                m=m,
                                factor=FACTORS[g],
                                cutoff=cutoff(m, t) * FACTORS[g],
                                rule=SCORES[c],
                                winner=p.METHODS[winner],
                                mse=mse[winner],
                                raw_mse=original[winner],
                                best=p.METHODS[oracle],
                                floor=mse[oracle],
                                clipped=result["clipped"][winner],
                                **{
                                    v: mse[p.METHODS.index(v)]
                                    for v in ("shared", "drift", "narrow", "ode")
                                },
                            )
                        )
    archive.save(str(j), **raw)
    elapsed = time.perf_counter() - tic
    print(seed, j, len(rows), elapsed, flush=True)
    return rows, dict(power=j, panel_s=elapsed)


def run(seed, source, name, replay, protocol=()):
    prior = OUT / source / "manifest.json"
    meta = json.loads(prior.read_text())
    require(meta["seed"] == seed, "Wrong candidates")
    arch = Archive(name, replay)
    rows, timing = [], []
    for j in p.POWER:
        a, b = panel(arch, seed, j, source, meta)
        rows.extend(a)
        timing.append(b)
    require(len(rows) == 10080, "Missing queries or candidates")
    arch.finish(
        dict(scores=rows, timing=timing),
        [
            Path(__file__),
            Path(p.__file__),
            Path(p.lower.__file__),
            ROOT / "notes/endpoint_select.md",
            prior,
            *protocol,
        ],
        seed=seed,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    run(p.PILOT, "endpoint_noisy", "endpoint_select", parser.parse_args().replay)
