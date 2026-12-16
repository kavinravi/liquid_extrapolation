"""Compare fixed and adaptive training at paired label and command budgets."""

import argparse
import json
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy

import mixing
from harness.storage import require
from scripts import mixing_design as d, mixing_errors as e
from scripts.readout_study import Archive
from scripts.sweep_summary import OUT
from src.pilot import ROOT, environment
from study.run import configure

PILOT = "mixing_active"
NAME = PILOT + "_replication"
SEEDS = tuple(range(59301, 59365))
BUDGETS = (4096, 32768)
CAPS = (4, 8, 12, 16)
LENGTHS = (4, 8, 16, 24, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192)
DESIGNS = ((1, "single"), *product(CAPS, d.POLICIES))
HEADS = ("point", "gate", "soft")
CASES = 1024


def learn(true, noise, cap, policy, seed):
    if policy == "single":
        v, gram, y = d.calibration(true, noise.reshape(-1, 2, 4))
        return v, mixing.NOISE**2 * np.linalg.inv(gram), dict(coarse=y, gram0=gram), len(noise)
    v, cov, trace = d.estimate(true, noise, cap, policy, seed)
    initial, reps = d.allocation(len(noise), cap)
    tokens = 8 * initial + sum(4 * t * w for t, w in enumerate(reps, 1))
    return v, cov, trace, tokens


def evaluate(tag, k, uv, err, cov):
    rows, raw = [], {}
    low = e.relative(k, uv, err, cov, LENGTHS)
    high = e.relative(k, uv, err, cov, LENGTHS, np.longdouble)
    for (n, a), (m, b) in zip(low, high, strict=True):
        require(n == m, "Different forecast sequence")
        raw.update({f"{q}_{n}": w for q, w in b.items()})
        raw.update({f"check_{q}_{n}": a[q] for q in (*HEADS, "coverage")})
        for name in HEADS:
            v = b[name]
            diff = abs(v - a[name])
            require(np.all((v >= 0) & (v <= 4 + 1e-12)), "Invalid conditional risk")
            rows.append(
                tag
                | dict(
                    head=name,
                    length=n,
                    mse=v.mean(),
                    coverage=b["coverage"].mean(),
                    rms_gap=np.sqrt(np.mean(diff**2)),
                    mean_gap=diff.mean(),
                    max_gap=diff.max(),
                    large_gap=int((diff > 0.001).sum()),
                )
            )
    return rows, raw


def run(seed, replay, metadata):
    pilot = seed == 59291
    folder = PILOT if pilot else NAME
    archive = Archive(f"{folder}/{seed}", replay)
    true = mixing.phases(seed)
    k, uv = e.probes(seed, CASES, max(LENGTHS))
    noise = mixing.noise(seed, max(BUDGETS))
    archive.save("data", parameters=true, noise=noise, kind=k, wd=uv)
    fits, scores = [], []
    for n, (cap, policy) in product(BUDGETS, DESIGNS):
        tag = dict(seed=seed, labels=n, cap=cap, policy=policy)
        tic = perf_counter()
        v, cov, trace, tokens = learn(true, noise[:n], cap, policy, seed)
        t = perf_counter()
        err = np.angle(np.exp(1j * (v - true)))
        rows, raw = evaluate(tag, k, uv, err, cov)
        elapsed = perf_counter() - t
        eig = np.linalg.eigvalsh(cov)
        fits.append(
            tag
            | dict(
                tokens=tokens,
                error=np.linalg.norm(err),
                radius=np.sqrt(eig[-1]),
                condition=eig[-1] / eig[0],
                standardized=err @ np.linalg.solve(cov, err),
                fit_s=t - tic,
                evaluation_s=elapsed,
            )
        )
        scores.extend(rows)
        archive.save(f"{n}_{cap}_{policy}", theta=v, covariance=cov, **trace, **raw)
    require(len(fits) == 34 and len(scores) == 1530, "Design count mismatch")
    sources = [
        Path(__file__),
        metadata,
        ROOT / f"notes/{PILOT}.md",
        *[Path(p.__file__) for p in (mixing, d, e, d.fit)],
    ]
    if not pilot:
        sources.append(ROOT / f"notes/{NAME}.md")
    archive.finish(dict(scores=scores, estimates=fits), sources, seed=seed, cases=CASES)
    print(seed, len(fits), len(scores), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=int, choices=range(4))
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    configure()
    pilot = args.worker is None
    name = PILOT if pilot else NAME
    seeds = (59291,) if pilot else SEEDS[args.worker :: 4]
    metadata = OUT / name / f"environment_{args.worker or 0}.json"
    if not args.replay:
        metadata.parent.mkdir(exist_ok=True)
        with metadata.open("x") as f:
            json.dump(
                environment("cpu")
                | dict(
                    seeds=seeds, scipy=scipy.__version__, longdouble=np.finfo(np.longdouble).nmant
                ),
                f,
                indent=2,
            )
    for seed in seeds:
        run(seed, args.replay, metadata)
