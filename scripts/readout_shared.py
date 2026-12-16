"""Solve the shifted scalar equations on a common displacement dictionary."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

import readouts as r
from harness.storage import require
from scripts import readout_map as m, readout_maps as maps
from scripts.readout_replication import NAME, PARENT
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash

PILOT = ("shared", "one", "two", "shortfit", "bigstep", "wide")


def real_features(x, b):
    F = m.features(x, b)[:, (2 * b + 1) ** 2 // 2 + 1 :]
    return np.column_stack((np.ones(len(x)), np.sqrt(2) * F.real, np.sqrt(2) * F.imag))


def solve(coeff, n=24, h=1 / 32, count=8, band=2, steps=6, rcond=0.001):
    """Fit all sites at once, constraining each iterate to the stated spatial bandwidth."""
    require(n > 2 * max(band, len(coeff) // 2), "Insufficient grid")
    x = m.sites(n)
    b = len(coeff) // 2
    w, d = m.windows(coeff.shape[-1] - 1, h, count)
    base = m.flatten(coeff @ w)
    target = m.grid.spatial(coeff @ d, n).reshape(-1, count)
    J = base[..., None] * (2j * np.pi * m.e.waves(b)[:, None, :])
    values = np.column_stack((base, J.reshape(len(base), -1)))
    P = real_features(x, band)
    weights = np.zeros((P.shape[1], 2))
    trace = {k: [] for k in ("theta", "sv", "residual", "rank", "norm")}
    for j in range(steps + 1):
        v = P @ weights
        pred = (m.features(x + v, b) @ values).real
        err = (target - pred[:, :count]).ravel()
        derivative = pred[:, count:].reshape(-1, count, 2)
        matrix = (derivative[:, :, None, :] * P[:, None, :, None]).reshape(len(err), -1)
        update, _, rank, sv = np.linalg.lstsq(matrix, err, rcond=rcond)
        proposal = weights + update.reshape(weights.shape)
        size = np.linalg.norm(proposal)
        for name, val in zip(trace, (weights, sv, err, rank, size), strict=True):
            trace[name].append(val)
        if j < steps:
            weights = proposal / max(1.0, size / (3 * h))
    return v.reshape(n, n, 2), {k: np.stack(v) for k, v in trace.items()}


def learn(method, coef):
    if method in maps.METHODS:
        return maps.learn(method, coef)
    require(method in PILOT, "Unknown estimator")
    h = 1 / 8 if method == "bigstep" else 1 / 32
    band = 4 if method == "wide" else 2
    count = {"one": 1, "two": 2}.get(method, 8)
    delta, trace = solve(coef, h=h, count=count, band=band, steps=1 if method == "shortfit" else 6)
    seq = m.tables(delta, band, round(2 / h))
    trace["sequence"] = seq
    return (
        seq,
        trace,
        dict(
            rank=trace["rank"][-1],
            smallest=trace["sv"][-1, -1],
            residual=np.linalg.norm(trace["residual"][-1]),
        ),
    )


def estimate(method, projection, inputs, target):
    tic = time.perf_counter()
    panels, trace, info = [], {}, {}
    for i, coef in enumerate(projection):
        seq, arrays, scores = learn(method, coef)
        panels.append(seq)
        trace.update({f"{k}_{i}": v for k, v in arrays.items()})
        info.update({f"{k}_{i}": v for k, v in scores.items()})
    bank = np.stack(panels)
    solve_s = time.perf_counter() - tic
    tic = time.perf_counter()
    alpha, sv, residual = m.instrument(
        inputs[:, 0, :2].astype(float),
        inputs[:, 0, 2].astype(int),
        inputs[..., 4].sum(1, dtype=float),
        target,
        bank,
    )
    trace.update(sensor=alpha, sv=sv, residual=residual)
    info.update(
        solve_s=solve_s, instrument_s=time.perf_counter() - tic, train=np.sqrt(np.mean(residual**2))
    )
    return bank, alpha, trace, info


def run(seed, replay, methods=PILOT, protocol="readout_shared"):
    pilot = seed == 50991
    parent, prior, name = (
        ("readout_pilot", "readout_identification", "readout_shared")
        if pilot
        else (PARENT, f"{NAME}/{seed}", f"{protocol}/{seed}")
    )
    arch = maps.Archive(name, replay)
    with r.installed():
        identity, keys, x, y = maps.study.observations(parent, seed)
    source = OUT / prior / "manifest.json"
    evidence = json.loads(source.read_text())
    require(
        evidence["study"] == identity and evidence["keys"] == keys and evidence["seed"] == seed,
        "Mismatched projection source",
    )

    def load(stem):
        path = maps.study.LOCAL / prior / "raw" / (stem + ".npz")
        require(file_hash(path) == evidence["files"]["raw/" + path.name], "Changed input")
        with np.load(path) as f:
            return {k: f[k] for k in f if k not in ("design", "sample")}

    projected = [load(f"projection_{i}")["project"] for i in range(2)]
    rows, blind = [], {}
    for j, task in enumerate(keys):
        states = load(task + "_truth")
        response = {k: v[:, j] for k, v in y.items()}
        for method in methods:
            bank, alpha, trace, info = estimate(
                method, [p[..., j] for p in projected], x["train"], response["train"]
            )
            row, test = maps.evaluate(bank, alpha, x, response, states)
            trace.update(test)
            if task.startswith("readouts_blind"):
                for k, v in trace.items():
                    np.testing.assert_array_equal(blind.setdefault((method, k), v), v, strict=True)
            arch.save(task + "_" + method, **trace)
            rows.append(
                dict(seed=seed, task=task, method=method, train_key=keys[task]["train"])
                | info
                | row
            )
        print(seed, task, len(rows), flush=True)
    require(len(rows) == len(keys) * len(methods), "Missing estimates")
    paths = [
        Path(__file__),
        source,
        OUT / parent / "plan.json",
        ROOT / "notes/readout_shared.md",
        ROOT / f"notes/{protocol}.md",
        *[
            Path(mod.__file__)
            for mod in (maps, m, r, maps.study, maps.readout_fit, maps.endpoint_shift)
        ],
    ]
    arch.finish(dict(scores=rows), paths, study=identity, seed=seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    run(50991, args.replay)
