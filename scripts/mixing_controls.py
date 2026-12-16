"""Matched follow-ups to the adaptive measurements with changed training hardware."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy

from harness.storage import require
from scripts import mixing_active as a


def run(folder, seed, replay, metadata, conditions, learn, sources):
    archive = a.Archive(f"{folder}/{seed}", replay)
    true = a.mixing.phases(seed)
    k, uv = a.e.probes(seed, a.CASES, max(a.LENGTHS))
    noise = a.mixing.noise(seed, max(n for n, _, _ in conditions))
    archive.save("data", parameters=true, noise=noise, kind=k, wd=uv)
    fits, scores = [], []
    for n, cap, policy in conditions:
        tag = dict(seed=seed, labels=n, cap=cap, policy=policy)
        tic = perf_counter()
        v, cov, trace = learn(true, noise[:n], cap, policy, seed)
        t = perf_counter()
        err = np.angle(np.exp(1j * (v - true)))
        rows, raw = a.evaluate(tag, k, uv, err, cov)
        elapsed = perf_counter() - t
        eig = np.linalg.eigvalsh(cov)
        initial, alloc = a.d.allocation(n, cap)
        tokens = 8 * initial + sum(4 * j * w for j, w in enumerate(alloc, 1))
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
    require(
        len(fits) == len(conditions) and len(scores) == len(fits) * len(a.LENGTHS) * len(a.HEADS),
        "Changed control study size",
    )
    archive.finish(
        dict(scores=scores, estimates=fits),
        [
            Path(__file__),
            metadata,
            *sources,
            *[Path(p.__file__) for p in (a, a.mixing, a.d, a.e, a.d.fit)],
        ],
        seed=seed,
        cases=a.CASES,
    )
    print(seed, len(fits), len(scores), flush=True)


def launch(study, pilot_seed, replication, conditions, learn):
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=int, choices=range(4))
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    a.configure()
    pilot = args.worker is None
    folder = study if pilot else study + "_replication"
    seeds = (pilot_seed,) if pilot else replication[args.worker :: 4]
    metadata = a.OUT / folder / f"environment_{args.worker or 0}.json"
    if not args.replay:
        metadata.parent.mkdir(exist_ok=True)
        with metadata.open("x") as f:
            json.dump(
                a.environment("cpu")
                | dict(
                    seeds=seeds, scipy=scipy.__version__, longdouble=np.finfo(np.longdouble).nmant
                ),
                f,
                indent=2,
            )
    sources = [Path(learn.__code__.co_filename).resolve(), a.ROOT / f"notes/{study}_pilot.md"]
    if not pilot:
        sources.append(a.ROOT / f"notes/{folder}.md")
    for seed in seeds:
        run(folder, seed, args.replay, metadata, conditions, learn, sources)
