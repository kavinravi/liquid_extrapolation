"""Use only late training residuals to update a Fourier velocity estimate."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from harness.storage import require
from scripts import endpoint as e, endpoint_fit as fit, endpoint_grid as g
from scripts.endpoint_pilot import NAME, PARENT, SEED
from scripts.endpoint_study import Archive, evaluate
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import configure, file_hash

METHODS = ("sample", "project", "line", "from_drift")


def correction(coef, beta, C, band):
    """Residual response uses zero reference and has no identity Jacobian term."""
    a, b = e.arguments(e.crop(coef, 2 * band), None, "basic")
    M, z = e.system(a, b, [0.0, 0.0], band)
    v = beta.copy()
    v[len(v) // 2, 0] += 1.0
    r = z + v.ravel() - M @ v.ravel()
    return np.linalg.solve(C, r).reshape(beta.shape)


def line_features(x, t, c, band):
    k = e.waves(band)
    freq = t[:, None] * (c @ k.T)
    return t[:, None] * np.sinc(freq) * np.exp(2j * np.pi * (x @ k.T + 0.5 * freq))


def update(method, x, t, residual, beta, C, design, features):
    if method in ("sample", "project"):
        if method == "sample":
            coef = e.moments(x, t, residual, 8, 3)
            raw = dict(coef=coef)
        else:
            obs = e.moments(x, t, residual, 6, 7)
            coef, path = g.regression(design, obs, 6, 7)
            raw = dict(coef=coef, path=path, obs=obs)
        delta = correction(coef, beta, C, 4)
    else:
        delta, _, rank, sv = np.linalg.lstsq(features, residual, rcond=None)
        require(rank == len(beta), "Rank deficient drift linearization")
        raw = dict(sv=sv)
    np.testing.assert_allclose(delta, delta[::-1].conj(), atol=1e-11, rtol=1e-10)
    return beta + (delta + delta[::-1].conj()) / 2, raw


def run(replay):
    configure()
    tasks, keys, x, t, y = fit.inputs(PARENT, SEED)
    source = fit.LOCAL / NAME / "raw/projection_8_11.npz"
    prior = OUT / NAME / "manifest.json"
    meta = json.loads(prior.read_text())
    require(
        meta["files"]["raw/" + source.name] == file_hash(source) and keys == meta["train"],
        "Unknown initialization",
    )
    with np.load(source) as f:
        means, rates = e.arguments(f["variable"], None, "basic")
    arch = Archive("endpoint_correction", replay)
    variable = np.flatnonzero(t > 1)
    drift = t[variable] @ y[variable] / (t[variable] @ t[variable])
    samples = variable[np.argsort(t[variable])[3::8]]
    x, t, y = x[samples], t[samples], y[samples]
    require(len(x) == 8192 and t.min() > 1, "Invalid correction data")
    start = time.perf_counter()
    design = e.moments(x, t, np.ones((len(t), 1)), 12, 14)
    design_s = time.perf_counter() - start
    arch.save("setup", design=design, samples=samples, drift=drift)
    rows = []
    for j, task in enumerate(tasks):
        cols = slice(2 * j, 2 * j + 2)
        a, b = means[..., cols], rates[..., cols]
        initial, _ = e.fit(a, b, [1.0, 0.0], 4)
        C, _ = e.system(a, b, [1.0, 0.0], 4)
        q = fit.queries(PARENT, SEED, task)
        start = time.perf_counter()
        features = line_features(x, t, drift[cols] + [1.0, 0.0], 4)
        feature_s = time.perf_counter() - start
        arch.save(task, C=C, initial=initial)
        for method in METHODS:
            beta = initial.copy()
            if method == "from_drift":
                beta.fill(0)
                beta[len(beta) // 2] = drift[cols]
            for i in range(5):
                data, raw = evaluate(beta, q)
                current = beta / max(1.0, np.linalg.norm(beta))
                start = time.perf_counter()
                pred, calls = g.simulate(x, t, g.real_matrix(current))
                residual = y[:, cols] - pred
                simulation_s = time.perf_counter() - start
                row = dict(
                    task=task,
                    seed=SEED,
                    train=keys[task],
                    method=method,
                    iteration=i,
                    design_s=design_s,
                    feature_s=feature_s,
                    simulation_s=simulation_s,
                    calls=calls,
                    train_rmse=np.sqrt(np.mean(residual**2)),
                )
                raw.update(pred=pred, residual=residual)
                if i < 4:
                    start = time.perf_counter()
                    beta, trace = update(method, x, t, residual, current, C, design, features)
                    row["update_s"] = time.perf_counter() - start
                    raw.update(trace)
                arch.save(f"{task}-{method}-{i}", **raw)
                rows.append(row | data)
            print(task, method, len(rows), flush=True)
    require(len(rows) == 160, "Missing iterations")
    arch.finish(
        dict(scores=rows),
        [
            Path(__file__),
            ROOT / "scripts/endpoint_pilot.py",
            ROOT / "notes/endpoint_correction.md",
            OUT / PARENT / "plan.json",
            OUT / (PARENT + "_intervention") / "manifest.json",
            prior,
        ],
        train=keys,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    run(**vars(parser.parse_args()))
