"""Compare local maps and generic velocity estimates from the same projected reading."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

import readouts as r
from harness.storage import require
from scripts import endpoint_shift, readout_fit, readout_map as m, readout_study as study
from scripts.endpoint_study import Archive
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash

METHODS = ("map", "single", "map4", "coarse", "field", "first", "field4")


def learn(method, coef, n=24):
    require(method in METHODS, "Unknown estimator")
    h = 1 / 8 if method == "coarse" else 1 / 32
    band = 4 if method in ("map4", "field4") else 2
    if method in ("field", "field4", "first"):
        v, trace = m.field(coef, 1 if method == "first" else 2)
        delta = m.microstep(v, n, h)
        trace["velocity"] = v
        score = dict(rank=trace["rank"], smallest=trace["sv"][-1], residual=trace["residual"])
    else:
        delta, path = m.registration(coef, n, h, count=1 if method == "single" else 8)
        trace = dict(path=path)
        score = dict(
            smallest=path[0, :, 3].min(),
            residual=path[-1, :, -1].mean(),
            truncated=np.mean(path[0, :, 3] <= np.maximum(1e-9, 0.01 * path[0, :, 2])),
        )
    seq = m.tables(delta, band, round(2 / h))
    trace.update(raw=delta, sequence=seq)
    return seq, trace, score


def calibrate(method, projection, z, cmd, t, y):
    tic = time.perf_counter()
    panels, trace, diagnostics = [], {}, {}
    for i, coef in enumerate(projection):
        seq, record, scores = learn(method, coef)
        panels.append(seq)
        trace.update({f"{k}_{i}": v for k, v in record.items()})
        diagnostics.update({f"{k}_{i}": v for k, v in scores.items()})
    maps = np.stack(panels)
    solve_s = time.perf_counter() - tic
    tic = time.perf_counter()
    alpha, sv, residual = m.instrument(z, cmd, t, y, maps)
    instrument_s = time.perf_counter() - tic
    trace.update(sensor=alpha, sv=sv, residual=residual)
    diagnostics.update(
        solve_s=solve_s, instrument_s=instrument_s, train=np.sqrt(np.mean(residual**2))
    )
    return maps, alpha, trace, diagnostics


def evaluate(maps, alpha, x, y, states):
    tic = time.perf_counter()
    row, trace = {}, {}
    for k in r.SPLITS[1:]:
        z, p = m.predict(x[k], maps, alpha)
        trace[k + "_state"], trace[k] = z, p
        row[k] = np.sqrt(np.mean((p - y[k]) ** 2))
        row[k + "_lift"] = np.sqrt(np.mean((z - states[k]) ** 2))
        if k == "id":
            row["id_ok"] = bool(row[k] < 0.5 * np.sqrt(np.mean(y[k] ** 2)))
    row["eval_s"] = time.perf_counter() - tic
    row["consistency"] = np.sqrt(np.mean((trace["mixed"] - trace["fine"]) ** 2))
    require(all(np.isfinite(v).all() for v in trace.values()), "Invalid predictions")
    return row, trace


def run(parent, name, prior, seed, replay, methods=METHODS, protocol=None):
    arch = Archive(name, replay)
    with r.installed():
        identity, keys, x, y = study.observations(parent, seed)
    source = OUT / prior / "manifest.json"
    evidence = json.loads(source.read_text())
    require(
        evidence["study"] == identity and evidence["keys"] == keys and evidence["seed"] == seed,
        "Changed study",
    )

    def load(stem):
        path = study.LOCAL / prior / "raw" / (stem + ".npz")
        require(evidence["files"]["raw/" + path.name] == file_hash(path), "Changed projection")
        return np.load(path)

    projected = []
    for i in range(2):
        with load(f"projection_{i}") as f:
            projected.append(f["project"])
    rows = []
    blind = {}
    inputs = x["train"]
    z, cmd, t = (
        inputs[:, 0, :2].astype(float),
        inputs[:, 0, 2].astype(int),
        inputs[..., 4].sum(1, dtype=float),
    )
    for j, task in enumerate(keys):
        with load(task + "_truth") as f:
            states = dict(f)
        for method in methods:
            maps, alpha, traces, info = calibrate(
                method, [v[..., j] for v in projected], z, cmd, t, y["train"][:, j]
            )
            row, test = evaluate(maps, alpha, x, {k: v[:, j] for k, v in y.items()}, states)
            traces.update(test)
            if task.startswith("readouts_blind"):
                for k, v in traces.items():
                    np.testing.assert_array_equal(blind.setdefault((method, k), v), v, strict=True)
            arch.save(task + "_" + method, **traces)
            rows.append(
                dict(seed=seed, task=task, method=method, train_key=keys[task]["train"])
                | info
                | row
            )
        print(seed, task, len(rows), flush=True)
    paths = [
        Path(__file__),
        source,
        ROOT / "notes/readout_maps.md",
        OUT / parent / "plan.json",
        *[Path(mod.__file__) for mod in (study, r, m, readout_fit, endpoint_shift)],
    ]
    if protocol:
        paths.append(ROOT / f"notes/{protocol}.md")
    arch.finish(dict(scores=rows), paths, study=identity, seed=seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    run("readout_pilot", "readout_maps", "readout_identification", 50991, args.replay)
