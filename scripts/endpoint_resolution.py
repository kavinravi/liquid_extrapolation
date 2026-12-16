"""Time resolution, spatial resolution and inversion at fixed grid sites."""

import argparse
import time
from pathlib import Path

import numpy as np

from harness.storage import require
from scripts import endpoint as e, endpoint_fit as fit, endpoint_grid as g
from scripts.endpoint_pilot import PARENT, SEED
from scripts.endpoint_study import Archive, evaluate
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import configure

SIZES = ((8, 11), (8, 19), (10, 19), (12, 19), (12, 27))


def estimates(means, rates, band):
    start = time.perf_counter()
    beta, info = e.fit(means, rates, [1.0, 0.0], 4)
    yield "weak", 4, beta, info, time.perf_counter() - start
    start = time.perf_counter()
    coarse, check = g.invert(means[0], rates[0], 64, band)
    fine, _ = g.invert(means[0], rates[0], 128, band)
    elapsed = time.perf_counter() - start
    for k in range(4, min(band, 10) + 1, 2):
        beta = e.crop(coarse, k)
        delta = np.abs(e.crop(fine, k) - beta).max()
        yield "grid", k, beta.reshape(-1, 2), check | {"grid_delta": delta}, elapsed


def run(replay):
    configure()
    tasks, keys, x, t, y = fit.inputs(PARENT, SEED)
    q = {task: fit.queries(PARENT, SEED, task) for task in tasks}
    arch = Archive("endpoint_resolution", replay)
    z = t > 1
    x, t, y = x[z], t[z], y[z]
    start = time.perf_counter()
    design = e.moments(x, t, np.ones((len(t), 1)), 24, 54)
    data = e.moments(x, t, y, 12, 27)
    moment_s = time.perf_counter() - start
    arch.save("moments", design=design, data=data)
    scores, timing = [], []
    for band, degree in SIZES:
        start = time.perf_counter()
        model, path = g.regression(design, data, band, degree)
        tag = f"{band}_{degree}"
        elapsed = time.perf_counter() - start
        arch.save("regression_" + tag, coef=model, path=path)
        cfg = dict(seed=SEED, basis=band, degree=degree)
        timing.append(
            cfg
            | dict(
                moment_s=moment_s, regression_s=elapsed, steps=len(path) - 1, final=path[-1].max()
            )
        )
        print(timing[-1], flush=True)
        if (band, degree) == SIZES[0]:
            with np.load(fit.LOCAL / "endpoint_pilot/raw/projection_8_11.npz") as old:
                np.testing.assert_allclose(model, old["variable"], rtol=1e-7, atol=1e-9)
        means, rates = e.arguments(model, None, "basic")
        for j, task in enumerate(tasks):
            cols = slice(2 * j, 2 * j + 2)
            for method, k, beta, info, seconds in estimates(
                means[..., cols], rates[..., cols], band
            ):
                row, raw = evaluate(beta, q[task])
                if method == "weak" and (band, degree) == SIZES[0]:
                    p = fit.LOCAL / f"endpoint_pilot/raw/{task}-projection_8_11_4_basic.npz"
                    with np.load(p) as old:
                        for key, arr in raw.items():
                            np.testing.assert_allclose(arr, old[key], rtol=1e-6, atol=2e-8)
                arch.save(f"{task}-{tag}_{method}_{k}", **raw)
                scores.append(
                    cfg
                    | dict(
                        task=task,
                        method=method,
                        field=k,
                        train=keys[task],
                        final=path[-1, cols].max(),
                        fit_s=seconds,
                    )
                    | info
                    | row
                )
        print(tag, len(scores), flush=True)
    require(len(scores) == 184, "Missing fits")
    arch.finish(
        dict(scores=scores, timing=timing),
        [
            Path(__file__),
            ROOT / "scripts/endpoint_pilot.py",
            ROOT / "notes/endpoint_resolution.md",
            OUT / PARENT / "plan.json",
            OUT / (PARENT + "_intervention") / "manifest.json",
            OUT / "endpoint_pilot/manifest.json",
        ],
        train=keys,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    run(**vars(parser.parse_args()))
