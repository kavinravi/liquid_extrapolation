"""Change flow family, keeping all observations, pilot estimators and case streams."""

import argparse
import json
import time
from functools import partial
from pathlib import Path

import numpy as np

import planar
import readouts as r
import torus
from harness.storage import open_bank, read_manifest, read_record, require
from scripts import (
    planar_weights as cells,
    readout_fit as f,
    readout_maps as maps,
    readout_shared as shared,
    readout_study as study,
)
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import configure

MAPS = ("map", "shared", "wide", "first", "field4", "field")
COPIED = ("field", "refined", "euler", "frozen")
RESTRICTED = ("discover", "project")
NOISE = (0.0, 0.1)
METHODS = (
    tuple(f"{m}_{i}" for m in RESTRICTED for i in range(4))
    + MAPS
    + tuple("copy_" + m for m in COPIED)
)


def inputs(parent, seed):
    root = study.LOCAL / parent
    meta = read_manifest(root)
    cfg = meta["config"]
    tasks = [f"planar_{a}_{b}" for a in planar.FAMILIES for b in planar.DIRECTIONS]
    require(
        meta == json.loads((OUT / parent / "plan.json").read_text())
        and cfg["tasks"] == tasks
        and seed in cfg["seeds"],
        "Mismatched study",
    )
    keys, x, y = {}, {}, {}
    for task in tasks:
        key = f"{task}/{seed}/swiglu"
        rec = read_record(root / "trials" / key / "attempt-001/record.json")
        require(
            rec["study"] == meta["identity"] and rec["key"] == key and rec["status"] == "ok",
            "Invalid baseline",
        )
        bank = open_bank(root, rec["data"])
        keys[task] = {k: v["key"] for k, v in rec["data"].items()}
        require(set(bank) == set(r.SPLITS), "Missing data")
        for k in r.SPLITS:
            inp, b = bank[k]
            if k not in x:
                x[k] = r.generate(seed, k, 32768 if k == "train" else 256)
            np.testing.assert_array_equal(inp.numpy(), x[k], strict=True)
            require(not b[:, :-1].any(), "Unexpected target")
            y.setdefault(k, []).append(b[:, -1, 0].numpy())
    return meta["identity"], keys, x, {k: np.column_stack(v).astype(float) for k, v in y.items()}


def truth(x, y, law):
    states = {}
    for k in r.SPLITS[1:]:
        z, v = planar.simulate(x[k], law)
        np.testing.assert_array_equal(v.astype("f").astype(float), y[k], strict=True)
        states[k] = z
    return states


def evaluate(predict, x, y, states):
    tic = time.perf_counter()
    row, trace = {}, {}
    for k in r.SPLITS[1:]:
        z, p = predict(x[k])
        trace[k], trace[k + "_state"] = p, z
        row[k] = np.sqrt(np.mean((p - y[k]) ** 2))
        row[k + "_lift"] = np.sqrt(np.mean((z - states[k]) ** 2))
    require(all(np.isfinite(v).all() for v in trace.values()), "Nonfinite estimate")
    row["eval_s"] = time.perf_counter() - tic
    row["id_ok"] = bool(row["id"] < 0.5 * np.sqrt(np.mean(y["id"] ** 2)))
    row["consistency"] = np.sqrt(np.mean((trace["mixed"] - trace["fine"]) ** 2))
    return row, trace


def methods(arrays, projections, j, x, y):
    target = y["train"]
    for kind in RESTRICTED:
        for row, trace in study.estimate(kind, j, arrays, projections, target):
            forecaster = partial(
                f.forecast,
                theta=trace["theta"],
                axes=trace["axes"],
                coef=trace["sensor"],
                span="three",
            )
            yield f"{kind}_{row['step']}", forecaster, trace, row["fit_s"], row["train"]
    for kind in MAPS:
        bank, alpha, trace, info = shared.estimate(
            kind, [a[2][..., j] for a in projections], x["train"], target
        )
        yield (
            kind,
            partial(shared.m.predict, maps=bank, coef=alpha),
            trace,
            info["solve_s"] + info["instrument_s"],
            info["train"],
        )
        if kind == "field":
            beta = np.stack([trace[f"velocity_{i}"] for i in range(2)])
            for solver in COPIED:
                tic = time.perf_counter()
                net, stored = cells.estimate(beta, solver, x["train"], target)
                elapsed = time.perf_counter() - tic
                yield (
                    "copy_" + solver,
                    partial(cells.predict, net),
                    stored,
                    elapsed,
                    np.sqrt(np.mean(stored["residual"] ** 2)),
                )


def run(parent, name, seed, replay, protocol=None):
    arch = study.Archive(name, replay)
    identity, keys, x, y = inputs(parent, seed)
    noise = np.random.default_rng([55371, seed]).normal(size=y["train"].shape)
    train = np.column_stack([y["train"] + sigma * noise for sigma in NOISE])
    arch.save("labels", training=train, noise=noise)
    arrays, projections, cost = study.design(x["train"], train, arch)
    scores = []
    for i, task in enumerate(keys):
        _, family, drift = task.split("_")
        response = {k: a[:, i] for k, a in y.items()}
        states = truth(x, response, planar.system(seed, family, drift))
        arch.save(task + "_reference", **states)
        for a, sigma in enumerate(NOISE):
            j = i + a * len(keys)
            response["train"] = train[:, j]
            tag = dict(task=task, seed=seed, train_key=keys[task]["train"], noise=sigma)
            for expected, piece in zip(
                METHODS, methods(arrays, projections, j, x, response), strict=True
            ):
                kind, predict, trace, fit_time, loss = piece
                require(kind == expected, "Wrong method")
                info, observed = evaluate(predict, x, response, states)
                arch.save(f"{task}_{a}_{kind}", **trace, **observed)
                scores.append(tag | dict(method=kind, train=loss, fit_s=fit_time) | info)
        print(seed, task, len(scores), flush=True)
    paths = [
        Path(__file__),
        ROOT / "notes/planar_recovery.md",
        OUT / parent / "plan.json",
        *[
            Path(mod.__file__)
            for mod in (
                planar,
                torus,
                r,
                cells,
                shared,
                maps,
                maps.m,
                maps.endpoint_shift,
                study,
                f,
            )
        ],
    ]
    if protocol:
        paths.extend([ROOT / f"notes/{protocol}.md", ROOT / f"scripts/{protocol}.py"])
    arch.finish(dict(scores=scores, timing=cost), paths, seed=seed, study=identity, keys=keys)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    configure()
    run("planar_pilot", "planar_recovery", 54991, parser.parse_args().replay)
