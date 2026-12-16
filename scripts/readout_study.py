"""Calibrate the readout on the same late labels used by every fitted sequence model."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

import readouts as r
from harness import TASKS
from harness.storage import open_bank, read_manifest, read_record, require
from scripts import readout_fit as fit
from scripts.endpoint_study import Archive
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import configure

PILOT = ("sample", "single", "drift", "first", "project", "discover", "wide", "one", "raw", "free")
ITERATED = ("project", "discover", "wide", "one", "raw")
LOCAL = ROOT / "results/local"


def observations(parent, seed):
    folder = LOCAL / parent
    meta = read_manifest(folder)
    cfg = meta["config"]
    require(
        meta == json.loads((OUT / parent / "plan.json").read_text())
        and seed in cfg["seeds"]
        and cfg["tasks"] == ["readouts_" + k for k in r.LAWS],
        "Wrong experiment",
    )
    keys, x, y = {}, {}, {}
    for task in cfg["tasks"]:
        key = f"{task}/{seed}/swiglu"
        rec = read_record(folder / "trials" / key / "attempt-001/record.json")
        require(rec["study"] == meta["identity"] and rec["key"] == key, "Mismatched trial")
        bank = open_bank(folder, rec["data"])
        keys[task] = {k: v["key"] for k, v in rec["data"].items()}
        truth = TASKS[task].batches(
            seed, cfg["eval_size"], cfg["training"]["steps"] * cfg["training"]["batch_size"]
        )
        require(bank.keys() == truth.keys(), "Incomplete case bank")
        for k in r.SPLITS:
            a, b = bank[k]
            for inp, ref in zip(bank[k], truth[k], strict=True):
                np.testing.assert_array_equal(inp.numpy(), ref.numpy(), strict=True)
            np.testing.assert_array_equal(a.numpy(), x.setdefault(k, a.numpy()), strict=True)
            require((b[:, :-1] == 0).all(), "Unmasked target")
            y.setdefault(k, []).append(b[:, -1, 0].numpy())
    return meta["identity"], keys, x, {k: np.column_stack(v).astype(float) for k, v in y.items()}


def design(inputs, y, arch):
    require(
        np.array_equal(inputs[:, :, 2], np.broadcast_to(inputs[:, 0:1, 2], inputs.shape[:2]))
        and np.array_equal(inputs[:, :, 4], np.broadcast_to(inputs[:, 0:1, 4], inputs.shape[:2])),
        "Mixed training motions",
    )
    x = inputs[:, 0, :2].astype(float)
    t = inputs[..., 4].sum(1, dtype=float)
    cmd = inputs[:, 0, 2].astype(int)
    data, rows = [], []
    for j in range(2):
        tic = time.perf_counter()
        mask = cmd == j
        proj = fit.Projection(x[mask], t[mask])
        built = time.perf_counter()
        sample = proj.sample(y[mask])
        measured = time.perf_counter()
        projected = proj.project(sample)
        done = time.perf_counter()
        arch.save(f"projection_{j}", design=proj.design, sample=sample, project=projected)
        rows.append(
            dict(
                command=j,
                n=mask.sum(),
                systems=y.shape[-1],
                design_s=built - tic,
                sample_s=measured - built,
                project_s=done - measured,
            )
        )
        data.append((proj, sample, projected))
    return (x, t, cmd), data, rows


def estimate(method, column, arrays, data, y):
    x, t, cmd = arrays
    span = method if method in ("wide", "one") else "three"
    count = 1 if method == "single" else 8
    steps = 3 if method in ITERATED else 0
    tic = time.perf_counter()
    traces, choices = {}, []
    for j, (_, sample, projected) in enumerate(data):
        coef = sample if method == "sample" else projected
        axes = None if method in ("discover", "wide", "one") else [fit.AXES[j]]
        proposal, tab = fit.recover(
            coef[..., column],
            axes=axes,
            count=count,
            modes={"drift": 0, "first": 1}.get(method, 2),
            rcond=1e-12 if method == "free" else 0.001,
        )
        traces[f"candidates_{j}"] = tab
        choices.append(proposal)
    loss, n, initial, inverse, rank, s = zip(*choices, strict=True)
    axes = np.stack(n)
    theta = np.stack(initial)
    traces.update(axes=axes, inverse=np.stack(inverse))
    info = dict(
        span=span,
        axes=json.dumps(n),
        rank_a=rank[0],
        rank_b=rank[1],
        smallest_a=s[0][-1],
        smallest_b=s[1][-1],
        weak_a=loss[0],
        weak_b=loss[1],
    )
    for i in range(steps + 1):
        norm = np.linalg.norm(theta, axis=1, keepdims=True)
        require(np.isfinite(norm).all(), "Nonfinite proposal")
        theta = theta / np.maximum(1, norm / 3)
        alpha, residual, sv = fit.calibrate(x, t, cmd, y, theta, axes, span)
        fit_s = time.perf_counter() - tic
        traces.update(theta=theta, sensor=alpha, sv=sv, residual=residual, norm=norm)
        row = (
            dict(
                method=method,
                step=i,
                clipped=int((norm > 3).sum()),
                fit_s=fit_s,
                train=np.sqrt(np.mean(residual**2)),
                theta=json.dumps(theta.tolist()),
                coef=json.dumps(alpha.tolist()),
            )
            | info
        )
        yield row, traces
        if i < steps:
            tic = time.perf_counter()
            delta = fit.residual_step(
                residual,
                cmd,
                theta,
                axes,
                inverse,
                [p[0] for p in data],
                count,
                "sample" if method == "raw" else "project",
            )
            theta = theta + delta
            traces = dict(axes=axes, delta=delta)


def diagnostics(grid, parameters, traces, span):
    drift, shear, sensor = parameters
    alpha, theta, axes = (traces[k] for k in ("sensor", "theta", "axes"))
    field_error = []
    for a, (v, n) in enumerate(zip(theta, axes, strict=True)):

        def velocity(w, d):
            m = (len(w) - 2) // 2
            if m == 0:
                return np.broadcast_to(w, grid.shape)
            arg = r.TAU * (grid @ d)[:, None] * np.arange(1, m + 1)
            q = np.cos(arg) @ w[2::2] + np.sin(arg) @ w[3::2]
            return w[:2] + q[:, None] * fit.perpendicular(d)

        true = np.r_[drift[a], (1 - 2 * a) * shear[a].ravel()]
        field_error.append(velocity(v, n) - velocity(true, np.eye(2)[a]))
    obs = fit.sensor(grid, span) @ alpha - r.observe(grid, sensor)
    traces.update(field_error=np.stack(field_error), sensor_error=obs)
    return dict(velocity=np.sqrt(np.mean(np.square(field_error))), sensor=np.sqrt(np.mean(obs**2)))


def run(parent, name, seed, replay, methods=PILOT, protocols=("readout_identification",)):
    configure()
    arch = Archive(name, replay)
    with r.installed():
        identity, keys, x, y = observations(parent, seed)
    a, b = "readouts_blindp", "readouts_blindm"
    require(
        keys[a]["train"] == keys[b]["train"] and keys[a]["id"] == keys[b]["id"], "Visible branch"
    )
    arrays, data, cost = design(x["train"], y["train"], arch)
    grid = np.stack(np.meshgrid(*([np.arange(32) / 32] * 2), indexing="ij"), -1).reshape(-1, 2)
    scores, references = [], {}
    for column, task in enumerate(keys):
        params = r.system(seed, task.removeprefix("readouts_"))
        states = {k: r.simulate(x[k], params)[0] for k in r.SPLITS[1:]}
        arch.save(task + "_truth", **states)
        for method in methods:
            for info, traces in estimate(method, column, arrays, data, y["train"][:, column]):
                i = info["step"]
                row = dict(seed=seed, task=task, train_key=keys[task]["train"]) | info
                row.update(diagnostics(grid, params, traces, info["span"]))
                tic = time.perf_counter()
                for k in r.SPLITS[1:]:
                    z, p = fit.forecast(
                        x[k], traces["theta"], traces["axes"], traces["sensor"], info["span"]
                    )
                    traces[k + "_lift"], traces[k] = z, p
                    truth = y[k][:, column]
                    row[k] = np.sqrt(np.mean((p - truth) ** 2))
                    row[k + "_lift"] = np.sqrt(np.mean((z - states[k]) ** 2))
                    if k == "id":
                        row["id_ok"] = bool(row[k] < 0.5 * np.sqrt(np.mean(truth**2)))
                row["eval_s"] = time.perf_counter() - tic
                row["consistency"] = np.sqrt(np.mean((traces["fine"] - traces["mixed"]) ** 2))
                if task in (a, b):
                    for k, arr in traces.items():
                        if k not in ("field_error", "sensor_error"):
                            np.testing.assert_array_equal(
                                arr, references.setdefault((method, i, k), arr), strict=True
                            )
                require(all(np.isfinite(q).all() for q in traces.values()), "Invalid prediction")
                arch.save(f"{task}_{method}_{i}", **traces)
                scores.append(row)
        print(seed, task, len(scores), flush=True)
    require(
        len(scores) == len(keys) * sum(4 if m in ITERATED else 1 for m in methods), "Incomplete"
    )
    sources = [
        Path(__file__),
        Path(fit.__file__),
        Path(r.__file__),
        OUT / parent / "plan.json",
        *[ROOT / f"notes/{p}.md" for p in protocols],
    ]
    arch.finish(dict(scores=scores, timing=cost), sources, study=identity, keys=keys, seed=seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    opts = parser.parse_args()
    run("readout_pilot", "readout_identification", 50991, opts.replay)
