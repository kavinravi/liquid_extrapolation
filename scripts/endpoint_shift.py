"""Estimate short transitions by inverting time-shifted averages of a late response."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

from harness.storage import require
from scripts import endpoint as e, endpoint_fit as fit
from scripts.endpoint_pilot import PARENT, SEED
from scripts.endpoint_study import Archive
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import configure, file_hash

WEIGHTS = ("atom", "box", "bump")
COUNTS = (2, 4, 2, 6)


def window(h, degree, weight):
    require(weight in WEIGHTS and np.all((0 <= h) & (h <= 0.5)), "Invalid shift")
    if weight == "atom":
        return e.time_basis(h + 1.25, degree)
    z, w = leggauss((degree + 4) // 2)
    z = (1 + z) / 2
    if weight == "bump":
        w *= 6 * z * (1 - z)
    return np.einsum("ijk,j->ik", e.time_basis(1 + h[:, None] + 0.5 * z, degree), w / 2)


def features(x, band):
    k = np.arange(-band, band + 1)
    a, b = np.exp(2j * np.pi * x.T[..., None] * k)
    return (a[:, :, None] * b[:, None, :]).reshape(len(x), -1)


def response(x, model, weights):
    phi = features(x, len(model) // 2)
    value = phi @ model.reshape(phi.shape[1], -1)
    return np.einsum("ijk,ij->ik", value.real.reshape(len(x), -1, 2), weights)


def inverse(model, weight):
    b = len(model) // 2
    w = window(np.array([0.0]), model.shape[2] - 1, weight)[0]
    u = np.einsum("xyic,i->xyc", model, w).reshape(-1, 2)
    jac = u[..., None] * (2j * np.pi * e.waves(b)[:, None, :])
    return np.column_stack((u, jac.reshape(-1, 4)))


def advance(x, h, model, weight, drift, coeff, steps):
    require(len(h) == len(x) and np.all(h > 0) and steps > 0, "Invalid steps")
    dt = h / steps
    w = window(dt, model.shape[2] - 1, weight)
    z = x.copy()
    path = np.empty((steps, 9, len(h), 5))
    for i in range(steps):
        target = z + response(z, model, w)
        target[:, 0] += dt
        v = z + dt[:, None] * (drift + [1.0, 0.0])
        for j in range(9):
            out = (features(v, len(model) // 2) @ coeff).real
            residual = v + out[:, :2] - target
            J = out[:, 2:].reshape(-1, 2, 2) + np.eye(2)
            path[i, j, :, :2] = v
            path[i, j, :, 2:4] = residual
            path[i, j, :, 4] = np.linalg.svdvals(J)[:, -1]
            if j < 8:
                v -= np.linalg.solve(J, residual[..., None])[..., 0]
        z = v
    require(np.isfinite(path).all(), "Nonfinite inverse")
    delta = z - x
    delta[:, 0] -= h
    return delta, path


def run(replay):
    configure()
    source = "endpoint_convergence"
    parent = OUT / source / "manifest.json"
    meta = json.loads(parent.read_text())

    def read(key):
        p = fit.LOCAL / source / key
        require(file_hash(p) == meta["files"][key], "Changed projection")
        return np.load(p)

    tasks, keys, *_ = fit.inputs(PARENT, SEED)
    require(keys == meta["train"], "Unexpected training records")
    q = {task: fit.queries(PARENT, SEED, task) for task in tasks}
    arch = Archive("endpoint_shift", replay)
    with read("raw/moments.npz") as saved:
        drift = saved["drift"]
    rows = []
    for b in (8, 10, 12):
        with read(f"raw/{b}_19_0_512.npz") as saved:
            model = saved["coef"]
        for j, task in enumerate(tasks):
            bank = q[task]
            x = bank["x"].numpy()
            t = bank["t"].numpy()[..., 0]
            y = bank["goal"].numpy()
            cols = slice(2 * j, 2 * j + 2)
            m = model[..., cols]
            for weight, mult in [("direct", 0), *((w, f) for w in WEIGHTS for f in (1, 4))]:
                start = time.perf_counter()
                row = dict(
                    task=task, seed=SEED, basis=b, weight=weight, factor=mult, train=keys[task]
                )
                raw = {}
                if mult:
                    coeff = inverse(m, weight)
                for k, (key, num) in enumerate(zip(fit.fo.TIMES, COUNTS, strict=True)):
                    if mult:
                        pred, path = advance(x, t[k], m, weight, drift[cols], coeff, mult * num)
                        raw[key + "_trace"] = path
                        peak = np.abs(path[:, -1, :, 2:4]).max((0, 2))
                        row[key + "_max"] = peak.max()
                        row[key + "_failed"] = int(np.sum(peak > 1e-9))
                        row[key + "_min"] = path[..., 4].min()
                    else:
                        pred = response(x, m, e.time_basis(t[k], 19))
                    require(np.isfinite(pred).all(), "Invalid prediction")
                    raw[key] = pred
                    row[key] = np.sqrt(np.mean((pred - y[k]) ** 2))
                row["seconds_s"] = time.perf_counter() - start
                arch.save(f"{task}-{b}-{weight}-{mult}", **raw)
                rows.append(row)
            print(b, task, len(rows), flush=True)
    require(len(rows) == 168, "Missing predictions")
    arch.finish(
        dict(scores=rows),
        [
            Path(__file__),
            ROOT / "scripts/endpoint_pilot.py",
            ROOT / "notes/endpoint_shift.md",
            parent,
            OUT / PARENT / "plan.json",
            OUT / (PARENT + "_intervention") / "manifest.json",
        ],
        train=keys,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    run(**vars(parser.parse_args()))
