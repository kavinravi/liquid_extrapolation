"""Fit independent physical fields in parallel columns of one endpoint regression."""

import json
import time

import numpy as np
import torch

import orbits
from harness import TASKS
from harness.storage import open_bank, read_manifest, read_record, require
from scripts import endpoint as e, orbit_forecast as fo
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash
from torus.models import Line

LOCAL = ROOT / "results/local"
PROJECTIONS = ((4, 5), (4, 11), (8, 11))
WINDOWS = ("basic", "pair", "boundary")


def inputs(name, seed):
    root = LOCAL / name
    meta = read_manifest(root)
    require(
        meta == json.loads((OUT / name / "plan.json").read_text())
        and seed in meta["config"]["seeds"],
        "Wrong study",
    )
    tasks = meta["config"]["tasks"]
    keys, ys = {}, []
    common = None
    for task in tasks:
        path = root / "trials" / task / str(seed) / "mean_4" / "attempt-001"
        rec = read_record(path / "record.json")
        require(
            rec["study"] == meta["identity"] and rec["key"] == f"{task}/{seed}/mean_4",
            "Wrong observations",
        )
        train = rec["data"]["train"]
        x, y = open_bank(root, {"train": train})["train"]
        keys[task] = train["key"]
        arr = x.numpy().reshape(-1, 5).astype(float)
        if ys:
            np.testing.assert_array_equal(arr, common)
        else:
            common = arr
        ys.append(y.numpy().reshape(-1, 4)[:, :2].astype(float) / orbits.SCALE)
    starts, t = common[:, :2], common[:, 4]
    require(
        len(t) == 131072 and np.sum(t == 1) == 65536 and np.all((1 <= t) & (t < 2)),
        "Changed sampling",
    )
    return tasks, keys, starts, t, np.column_stack(ys)


def queries(name, seed, task):
    folder = name + "_intervention"
    key = f"raw/{task}-{seed}.npz"
    path = LOCAL / folder / key
    meta = json.loads((OUT / folder / "manifest.json").read_text())
    require(meta["files"][key] == file_hash(path), "Changed independent queries")
    with np.load(path) as f:
        return {k: torch.from_numpy(f[k]) for k in ("x", "t", "velocity", "goal")}


def tables(x, t, y, save, timing):
    start = time.perf_counter()
    z = t > 1
    v = t[z]
    w = t[~z]
    d = (v @ y[z]) / (v @ v)
    ref = np.tile([1.0, 0.0], len(d) // 2)
    obs = e.moments(x[z], v, np.column_stack((y[z], v)), 8, 11)
    at = e.moments(x[~z], w, np.column_stack((y[~z], w)), 8, 0)
    data, unit = obs[..., :-1], at[..., :-1]
    timing["observations"] = time.perf_counter() - start
    save("empirical", dict(variable=obs, at_one=at, drift=d))
    yield "raw", data, unit, ref
    yield "center", data - obs[..., -1:] * d, unit - at[..., -1:] * d, ref + d
    start = time.perf_counter()
    design = e.moments(x[z], v, np.ones((len(v), 1)), 16, 22)
    fixed = e.moments(x[~z], w, np.ones((len(w), 1)), 16, 0)
    timing["design"] = time.perf_counter() - start
    save("design", dict(variable=design, at_one=fixed))
    for band, degree in PROJECTIONS:
        start = time.perf_counter()
        label = f"projection_{band}_{degree}"
        model = e.project(design, data, band, degree)
        anchor = e.project(fixed, unit, band, 0)
        timing[label] = time.perf_counter() - start
        save(label, dict(variable=model, at_one=anchor))
        yield label, e.crop(model, 8), e.crop(anchor, 8), ref


def by_field(x, t, y, tasks, save, timing):
    z = t > 1
    d = t[z] @ y[z] / (t[z] @ t[z])
    for j, task in enumerate(tasks):
        beta = np.zeros((25, 2), complex)
        beta[12] = d[2 * j : 2 * j + 2]
        yield task, "constant", 2, "basic", beta, {}, 0.0
    for label, coef, unit, ref in tables(x, t, y, save, timing):
        for window in WINDOWS:
            means, rates = e.arguments(coef, unit, window)
            for band in (2, 4):
                for j, task in enumerate(tasks):
                    start = time.perf_counter()
                    cols = slice(2 * j, 2 * j + 2)
                    beta, info = e.fit(means[..., cols], rates[..., cols], ref[cols], band)
                    yield task, label, band, window, beta, info, time.perf_counter() - start


@torch.inference_mode()
def evaluate(task, band, beta, q):
    x, t = q["x"], q["t"]
    z = x.expand(len(t), -1, 2)
    net = Line(TASKS[task], 32, rule="mean", steps=8, band=band).double().eval()
    norm = np.linalg.norm(beta)
    e.assign(net, beta / max(1.0, norm))
    tic = time.perf_counter()
    fixed = fo.step(net, z, t)
    elapsed = time.perf_counter() - tic
    tic = time.perf_counter()
    accurate, n = fo.integrate(net, z, t)
    seconds = time.perf_counter() - tic
    rate = net.perturbation(x)
    row = dict(
        norm=norm,
        clipped=bool(norm > 1),
        evaluations=n,
        fixed_s=elapsed,
        adaptive_s=seconds,
        velocity=fo.scores(rate, q["velocity"]),
    )
    row.update(fo.columns(fo.TIMES, accurate, q["goal"]))
    row.update({"fixed_" + k: v for k, v in fo.columns(fo.TIMES, fixed, q["goal"]).items()})
    raw = dict(beta=beta, fixed=fixed.numpy(), accurate=accurate.numpy(), rate=rate.numpy())
    require(all(np.isfinite(arr).all() for arr in raw.values()), "Nonfinite forecast")
    return row, raw
