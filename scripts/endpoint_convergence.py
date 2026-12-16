"""Check the effect of iteration count and drift removal on fitted response moments."""

import argparse
import time
from pathlib import Path

import numpy as np

from harness.storage import require
from scripts import endpoint as e, endpoint_fit as fit, endpoint_grid as g
from scripts.endpoint_resolution import PARENT, SEED, SIZES
from scripts.endpoint_study import Archive, evaluate
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import configure


def trend(band, degree, drift):
    a = np.zeros((2 * band + 1, 2 * band + 1, degree + 1, len(drift)), complex)
    a[band, band, 0] = 1.5 * drift
    a[band, band, 1] = 0.5 / np.sqrt(3.0) * drift
    return a


def run(replay):
    configure()
    tasks, keys, x, t, y = fit.inputs(PARENT, SEED)
    q = {task: fit.queries(PARENT, SEED, task) for task in tasks}
    arch = Archive("endpoint_convergence", replay)
    z = t > 1
    x, t, y = x[z], t[z], y[z]
    tic = time.perf_counter()
    drift = t @ y / (t @ t)
    design = e.moments(x, t, np.ones((len(t), 1)), 24, 54)
    obs = e.moments(x, t, np.column_stack((y, t)), 12, 27)
    data = obs[..., :-1]
    centered = data - obs[..., -1:] * drift
    moment_s = time.perf_counter() - tic
    arch.save("moments", design=design, obs=obs, drift=drift)
    with np.load(fit.LOCAL / "endpoint_resolution/raw/moments.npz") as old:
        np.testing.assert_array_equal(old["design"], design)
        np.testing.assert_allclose(old["data"], data, rtol=1e-12, atol=1e-14)
    scores, timing = [], []
    for b, d in SIZES[1:]:
        for center, limit in ((False, 512), (True, 96), (True, 512)):
            tic = time.perf_counter()
            model, path = g.regression(design, centered if center else data, b, d, steps=limit)
            if center:
                model += trend(b, d, drift)
            elapsed = time.perf_counter() - tic
            tag = f"{b}_{d}_{int(center)}_{limit}"
            arch.save(tag, coef=model, path=path)
            cfg = dict(seed=SEED, basis=b, degree=d, center=center, limit=limit)
            timing.append(
                cfg
                | dict(
                    steps=len(path) - 1,
                    final=path[-1].max(),
                    moment_s=moment_s,
                    regression_s=elapsed,
                )
            )
            print(tag, len(path) - 1, path[-1].max(), elapsed, flush=True)
            means, rates = e.arguments(model, None, "basic")
            for j, task in enumerate(tasks):
                cols = slice(2 * j, 2 * j + 2)
                tic = time.perf_counter()
                v, info = g.invert(means[0, ..., cols], rates[0, ..., cols], 64, 8)
                seconds = time.perf_counter() - tic
                for k in (4, 8):
                    row, raw = evaluate(e.crop(v, k).reshape(-1, 2), q[task])
                    arch.save(f"{task}-{tag}_{k}", **raw)
                    scores.append(
                        cfg
                        | dict(
                            task=task,
                            field=k,
                            train=keys[task],
                            final=path[-1, cols].max(),
                            fit_s=seconds,
                        )
                        | info
                        | row
                    )
    require(len(scores) == 192, "Missing fits")
    arch.finish(
        dict(scores=scores, timing=timing),
        [
            Path(__file__),
            ROOT / "notes/endpoint_convergence.md",
            ROOT / "scripts/endpoint_resolution.py",
            ROOT / "scripts/endpoint_pilot.py",
            OUT / PARENT / "plan.json",
            OUT / (PARENT + "_intervention") / "manifest.json",
            OUT / "endpoint_resolution/manifest.json",
        ],
        train=keys,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    run(**vars(parser.parse_args()))
