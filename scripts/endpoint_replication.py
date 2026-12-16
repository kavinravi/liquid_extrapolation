"""Replayable identification and nonlinear refinement on the 24 other physical draws."""

import argparse
import time
from pathlib import Path

import numpy as np

from harness.storage import require
from scripts import endpoint as e, endpoint_correction as correct, endpoint_fit as fit
from scripts import endpoint_grid as g, endpoint_newton as gn
from scripts.endpoint_study import Archive, evaluate
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import configure

NAME = "endpoint_replication"
PARENT = "torus_replication"
SEEDS = range(46001, 46025)
INITIAL = ("drift", "empirical", "weak", "grid4", "grid8")
LENGTHS = {"sample": 4, "project": 4, "line": 4, "gn_weak": 4, "gn_empirical": 4, "gn_drift": 8}


def project(x, t, y, arch):
    indices = np.flatnonzero(t > 1)
    pos = indices[np.argsort(t[indices])[3::8]]
    x, t, y = x[indices], t[indices], y[indices]
    require(len(t) == 65536 and len(pos) == 8192, "Unexpected sample sizes")
    tic = time.perf_counter()
    drift = t @ y / (t @ t)
    obs = e.moments(x, t, np.column_stack((y, t)), 12, 19)
    data = obs[..., :-1]
    empirical = e.arguments(e.crop(data - obs[..., -1:] * drift, 8), None, "basic")
    moment_s = time.perf_counter() - tic
    tic = time.perf_counter()
    design = e.moments(x, t, np.ones((len(t), 1)), 24, 38)
    design_s = time.perf_counter() - tic
    arch.save("setup", indices=pos, obs=obs, drift=drift, design=design)
    timing = []
    result = {}
    for method, b, d, limit in (("weak", 8, 11, 96), ("grid", 12, 19, 512)):
        tic = time.perf_counter()
        coef, path = g.regression(design, data, b, d, steps=limit)
        result[method] = e.arguments(coef, None, "basic")
        elapsed = time.perf_counter() - tic
        arch.save(method, coef=coef, path=path)
        timing.append(
            dict(
                method=method,
                steps=len(path) - 1,
                limit=limit,
                final=path[-1].max(),
                unresolved=int((path[-1] > 1e-10).sum()),
                moment_s=moment_s,
                design_s=design_s,
                regression_s=elapsed,
            )
        )
    return pos, drift, empirical, result["weak"], result["grid"], timing


def initialize(j, drift, empirical, weak, grid):
    cols = slice(2 * j, 2 * j + 2)
    v = np.zeros((81, 2), complex)
    v[40] = drift[cols]
    values = {"drift": (v, {})}
    for name, (a, b), ref in (
        ("empirical", empirical, [1, 0] + drift[cols]),
        ("weak", weak, [1, 0]),
    ):
        tic = time.perf_counter()
        a, b = a[..., cols], b[..., cols]
        beta, info = e.fit(a, b, ref, 4)
        C, _ = e.system(a, b, ref, 4)
        values[name] = beta, info | {"fit_s": time.perf_counter() - tic}
    tic = time.perf_counter()
    a, b = (arg[0, ..., cols] for arg in grid)
    v, info = g.invert(a, b, 64, 8)
    seconds = time.perf_counter() - tic
    fine, _ = g.invert(a, b, 128, 8)
    for k in (4, 8):
        delta = np.max(np.abs(e.crop(v - fine, k)))
        values["grid" + str(k)] = (
            e.crop(v, k).reshape(-1, 2),
            info | dict(fit_s=seconds, grid_delta=delta),
        )
    require(tuple(values) == INITIAL, "Initialization mismatch")
    return values, C


def clip(v):
    return v / max(1.0, np.linalg.norm(v))


def sequence(method, beta, x, t, y, C, design, features):
    v = clip(beta)
    for i in range(1, LENGTHS[method] + 1):
        tic = time.perf_counter()
        if method.startswith("gn_"):
            beta, info, raw = gn.step(x[7::16], t[7::16], y[7::16], v)
            info["proposal_norm"] = np.linalg.norm(v + raw["delta"])
        else:
            pred, calls = g.simulate(x, t, g.real_matrix(v))
            residual = y - pred
            beta, raw = correct.update(method, x, t, residual, v, C, design, features)
            raw.update(pred=pred, residual=residual)
            info = dict(calls=calls, train_rmse=np.sqrt(np.mean(residual**2)))
        info["update_s"] = time.perf_counter() - tic
        v = clip(beta)
        yield i, beta, info, raw


def id_error(row):
    return np.hypot(row["one"], row["second"]) / np.sqrt(2.0)


def panel(task, seed, key, j, arrays, init, C, design, arch):
    x, t, y = arrays
    y = y[:, 2 * j : 2 * j + 2]
    tic = time.perf_counter()
    features = correct.line_features(x, t, init["drift"][0][40].real + [1.0, 0.0], 4)
    feature_s = time.perf_counter() - tic
    arch.save(task, C=C)
    q = fit.queries(PARENT, seed, task)
    truth = gn.tighter(task, seed, q)
    arch.save(task + "-truth", **truth)
    scores, checks = [], []
    bare = q["goal"][:2].square().mean().sqrt().item()

    def assess(method, i, beta, info, trace):
        cfg = dict(task=task, seed=seed, train=key, method=method, iteration=i)
        row, raw = evaluate(beta, q)
        current = id_error(row)
        baseline = scores[0]["id_rmse"] if scores else current
        scores.append(
            cfg
            | dict(
                id_rmse=current,
                drift_id=baseline,
                bare_id=bare,
                qualified=bool(current < min(baseline, bare / 2)),
                feature_s=feature_s if method == "line" else 0.0,
            )
            | info
            | row
        )
        if method in INITIAL[1:] or (
            method in ("project", "gn_weak", "gn_empirical", "gn_drift") and i == LENGTHS[method]
        ):
            check, answer = gn.precision(clip(beta), q, truth, raw["accurate"])
            checks.append(cfg | check)
            raw.update(tight=answer)
        arch.save(f"{task}-{method}-{i}", **raw, **trace)

    for method, (v, info) in init.items():
        assess(method, 0, v, info, {})
    for method in LENGTHS:
        initial = method[3:] if method.startswith("gn_") else "weak"
        for args in sequence(method, init[initial][0], x, t, y, C, design, features):
            assess(method, *args)
    require(len(scores) == 33 and len(checks) == 8, "Incomplete panel")
    return scores, checks


def run(seed, replay):
    start = time.perf_counter()
    tasks, keys, x, t, y = fit.inputs(PARENT, seed)
    arch = Archive(f"{NAME}/{seed}", replay)
    pos, drift, empirical, weak, grid, timing = project(x, t, y, arch)
    arrays = x[pos], t[pos], y[pos]
    tic = time.perf_counter()
    design = e.moments(arrays[0], arrays[1], np.ones((len(pos), 1)), 12, 14)
    timing.append(dict(method="project", design_s=time.perf_counter() - tic))
    arch.save("residual", design=design)
    scores, checks = [], []
    for j, task in enumerate(tasks):
        init, C = initialize(j, drift, empirical, weak, grid)
        a, b = panel(task, seed, keys[task], j, arrays, init, C, design, arch)
        scores.extend(a)
        checks.extend(b)
        print(seed, replay, task, len(scores), time.perf_counter() - start, flush=True)
    require(len(scores) == 264 and len(checks) == 64, "Missing systems")
    arch.finish(
        dict(scores=scores, precision=checks, timing=timing),
        [
            Path(__file__),
            Path(correct.__file__),
            Path(gn.__file__),
            Path(gn.torus_scores.__file__),
            Path(gn.torus.__file__),
            ROOT / "scripts/endpoint_pilot.py",
            ROOT / "notes/endpoint_replication.md",
            OUT / PARENT / "plan.json",
            OUT / (PARENT + "_intervention") / "manifest.json",
        ],
        seed=seed,
        train=keys,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", type=int, choices=(0, 1))
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    configure()
    (OUT / NAME).mkdir(exist_ok=True)
    for seed in SEEDS[args.worker :: 2]:
        run(seed, args.replay)
