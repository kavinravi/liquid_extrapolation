"""Compute the exact posterior in two rotation worlds with a hidden sign per reset cell."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import scipy
from scipy.special import expit

from harness.storage import require
from scripts.readout_study import Archive
from scripts.sweep_summary import OUT
from src.pilot import ROOT, environment
from study.run import configure

PILOT = "switch_repeat_bayes"
NAME = PILOT + "_replication"
DRAWS = tuple(range(58101, 58357))
PILOT_SEEDS = tuple(range(58081, 58097))
COUNTS = (4096, 16384, 65536)
METHODS = ("prior", "common", "bayes", "bit", "signs")
HORIZONS = ("short", "half", "full", "twice")


def sizes(n):
    return tuple(sorted({1, 4, 16, 64, 256, 1024, 4096, n}))


def law(n, cap):
    """Keep the original alternative fixed with cap=1 or vary it with the allowed repetitions."""
    require(n % cap == 0 and 1 <= cap <= n, "Invalid cap")
    cells = n // cap
    speed = 0.75 * n ** (-0.125) * cap ** (-0.375)
    nu = 0.8 * cells ** (-0.125)
    c = np.sqrt(1 - nu**2)
    horizon = n**0.375 * cap**0.125
    return cells, speed, nu, c, horizon


def signal(x, t, signs, speed, nu, c):
    cells = len(signs)
    u = 3 * x
    j = np.floor(u).astype(int)
    mask = j == 2
    loc = cells * (u[mask] - 2)
    idx = np.floor(loc).astype(int)
    base = np.sqrt(6.0) * np.sin(np.pi * (u - j))
    first = (j == 0) * base
    second = (j == 1) * base
    y0 = first * np.cos(speed * t) + second * np.sin(speed * t)
    common = first * np.cos(speed * t / c) + second * c * np.sin(speed * t / c)
    bump = np.sqrt(6.0) * nu * np.sin(np.pi * (loc - idx)) * np.sin(speed * t[mask] / c)
    y1 = common.copy()
    y1[mask] = bump * signs[idx]
    return y0, y1, mask, idx, bump


def posterior(y, y0, y1, mask, idx, bump, cells):
    # On a bump cell the base mean is zero. Sum its two Gaussian likelihoods analytically.
    known = (y1[~mask] - y0[~mask]) @ (y[~mask] - 0.5 * (y0[~mask] + y1[~mask]))
    score = np.bincount(idx, weights=y[mask] * bump, minlength=cells)
    mixture = (np.logaddexp(score, -score) - np.log(2.0)).sum() - 0.5 * (bump @ bump)
    oracle = known + y1[mask] @ (y[mask] - 0.5 * y1[mask])
    return known, mixture, oracle, score


def coefficients(speed, nu, c, t):
    ang = speed * np.asarray(t)
    return (
        np.array([np.cos(ang), np.sin(ang)]),
        np.array([np.cos(ang / c), c * np.sin(ang / c)]),
        nu * np.sin(ang / c),
    )


def losses(scenario, signs, posterior0, law0):
    """Integrate predictions on the continuum using the normalized, disjoint basis."""
    cells, speed, nu, c, h = law0
    known, mix, oracle, score = posterior0
    a, b, amp = coefficients(speed, nu, c, [1, h / 2, h, 2 * h])
    gap2 = ((a - b) ** 2).sum(0)
    signs_mean = np.tanh(score)
    mse = np.mean(signs_mean**2)
    overlap = signs_mean @ signs / cells
    p = expit(known + mix)
    probs = (0.5, expit(known), p, float(scenario), expit(oracle))
    for method, q in zip(METHODS, probs, strict=True):
        fitted = (
            (mse, overlap)
            if method in ("bayes", "bit")
            else (1.0, 1.0)
            if method == "signs"
            else (0.0, 0.0)
        )
        original = (scenario - q) ** 2 * gap2
        residual = (scenario + q * q * fitted[0] - 2 * scenario * q * fitted[1]) * amp**2
        score2 = original + np.maximum(0.0, residual)
        require(np.all(np.isfinite(score2)) and score2.min() >= 0, "Invalid prediction error")
        result = dict(
            method=method,
            belief=q,
            wrong=0.5 if q == 0.5 else int((q > 0.5) != scenario),
            projected=original[2],
            full_gap=gap2[2] ** 0.5,
            **dict(zip(HORIZONS, score2, strict=True)),
        )
        if method == "bayes":
            result.update(
                remaining=4 * p * (1 - p),
                posterior_risk=p * (1 - p) * gap2[2] + (p - p * p * mse) * amp[2] ** 2,
            )
        yield result


def experiment(archive, seed, n, caps):
    rng = np.random.default_rng([58270, seed, n])
    x = rng.random(n)
    signs = 2 * rng.integers(0, 2, n, dtype=np.int8) - 1
    t = rng.uniform(0.5, 1.0, n) * rng.choice([-1.0, 1.0], n)
    noise = rng.normal(size=n)
    root = f"{seed}_{n}"
    archive.save(root, starts=x, signs=signs, times=t, noise=noise)
    for repeats in caps:
        starts = x[: n // repeats].repeat(repeats)
        for cap in sorted({1, repeats}):
            params = law(n, cap)
            cells, speed, nu, c, h = params
            sign = signs[:cells]
            data = signal(starts, t, sign, speed, nu, c)
            y0, y1, mask, idx, bump = data
            answers = {}
            for world, mean in enumerate((y0, y1)):
                observed = mean + noise
                fit = posterior(observed, *data, cells)
                answers[f"y{world}"] = observed
                answers[f"z{world}"] = fit[-1]
                tag = dict(
                    seed=seed,
                    n=n,
                    repeats=repeats,
                    cap=cap,
                    cells=cells,
                    speed=speed,
                    alt_speed=speed / c,
                    nu=nu,
                    horizon=h,
                    world=world,
                    unique_inputs=n // repeats,
                    affected=int(mask.sum()),
                    seen=int(len(np.unique(idx))),
                    base_llr=fit[0],
                    bump_llr=fit[1],
                    sign_llr=fit[2],
                )
                for row in losses(world, sign, fit, params):
                    yield tag | row
            archive.save(f"{root}_{repeats}_{cap}", **answers)


def run(worker, replay, pilot):
    name = PILOT if pilot else NAME
    seeds = PILOT_SEEDS if pilot else DRAWS[worker::4]
    out = OUT / name
    env = out / f"environment_{worker}.json"
    if not replay:
        out.mkdir(exist_ok=True)
        with env.open("x") as f:
            json.dump(
                environment("cpu")
                | dict(scipy=scipy.__version__, precision="float64", seeds=seeds),
                f,
                indent=2,
            )
    archive = Archive(f"{name}/{worker}", replay)
    counts = COUNTS[:2] if pilot else COUNTS
    rows = []
    for seed, n in product(seeds, counts):
        rows.extend(experiment(archive, seed, n, sizes(n)))
        if n == counts[-1]:
            print(seed, len(rows), flush=True)
    require(
        len(rows) == len(seeds) * sum(2 * len(sizes(n)) - 1 for n in counts) * 2 * len(METHODS),
        "Missing cases",
    )
    sources = [env, Path(__file__), ROOT / f"notes/{PILOT}.md"]
    if not pilot:
        sources += [ROOT / f"notes/{NAME}.md", ROOT / "scripts/switch_repeat_summary.py"]
    archive.finish(dict(scores=rows), sources, seeds=list(seeds), counts=list(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=int, choices=range(4))
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    configure()
    run(args.worker or 0, args.replay, args.worker is None)
