"""Propagation error versus calibration error, using the original noisy histories."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from scipy.optimize import least_squares

from harness import TASKS
from harness.plan import digest
from harness.storage import require
from interference import HALF, installed, parameters, simulate
from phasecorrect import nominal, predict
from scripts.compare import write_csv
from scripts.exposure_contrasts import load, rows
from scripts.interference_contrasts import STUDIES
from scripts.interference_depth import alternatives
from scripts.interference_scores import NAMES, rms
from scripts.sweep_summary import OUT, index
from src.pilot import ROOT
from study.run import configure, file_hash, put_data, write_json

SCALES = (0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32)
METHODS = ("shared", "least", "privileged")


def design(x):
    x = x.astype(float)
    b = x[:, 0, 3].astype(int)
    k = x.shape[1] - 1
    half = x[:, -1, 4] * x[:, -1, 5] * HALF
    theta = x[np.arange(len(x)), 0, b] * HALF
    d = (1 - x[:, :-1, 5]) * HALF
    require(
        k % 2 == 0
        and np.all((d != 0).sum(1) == 2)
        and np.all((d == 0) | (d == d.max(1, keepdims=True)))
        and np.all(x[:, :-1, 3] == b[:, None])
        and np.all(x[:, -1, 3] == 1 - b)
        and np.all(x[np.arange(len(x)), 0, 1 - b] == 1),
        "Unexpected calibration",
    )
    h = np.sin(d[:, ::2].sum(1) - d[:, 1::2].sum(1))
    r = np.sqrt(1 - h * h)
    q = np.sin(2 * d.max(1)) ** 2 / 2
    terms = np.column_stack((h * h, q, np.sin(d[:, -1]) ** 2))
    return -np.sin(2 * theta) * r, h, r * half, terms


def sensor(features, beta, bend=0.0):
    a, h, t, u = features
    if bend:
        u = u / (1 + bend * u**2)
    arg = t * (1 - u @ beta)
    c, s = np.cos(arg), np.sin(arg)
    return a * (s - h * c), (-a * t * (c + h * s))[:, None] * u


def least(features, y):
    active = features[-1].any(axis=0)
    log = []

    def unpack(b):
        beta = np.zeros(3)
        beta[active] = b
        return beta

    def loss(b):
        beta = unpack(b)
        pred, jac = sensor(features, beta)
        err = pred - y
        log.append([*beta, rms(err), np.linalg.norm(jac[:, active].T @ err)])
        return err

    result = least_squares(
        loss,
        np.zeros(sum(active)),
        bounds=(-1, 1),
        jac=lambda b: sensor(features, unpack(b))[1][:, active],
        x_scale="jac",
        ftol=1e-12,
        gtol=1e-12,
        xtol=1e-12,
        max_nfev=64,
    )
    require(result.success and len(log) == result.nfev, "Coefficient solve failed")
    return unpack(result.x), np.asarray(log)


def commands():
    rng = np.random.default_rng(984141)
    x = np.zeros((256, 32, 6))
    x[:, 0, :2] = rng.uniform(-2, 2, (len(x), 2))
    x[:, 0, 2] = x[..., 4] = 1
    x[..., 3] = rng.integers(2, size=x.shape[:2])
    v = rng.uniform(0.5, 1, x.shape[:2])
    for e in SCALES:
        x[..., 5] = np.arccos(e * v) / HALF
        yield str(e), x.copy(), (8, 16, 24, 32)


def forecasts(x, fitted):
    a = torch.from_numpy(x)

    def correct(beta):
        return predict(a, torch.as_tensor(beta, dtype=a.dtype).expand(*x.shape[:2], 3))[0].numpy()

    _, after, _ = nominal(a[..., 3], torch.zeros_like(a[..., 3]), a[:, 0, :2])
    out = dict(
        nominal=(after.remainder(4) * HALF).cos().numpy(),
        quadratic=correct([-0.5, 0, 0]),
        fixed=correct([0, 0, 0]),
    )
    for name, beta in fitted.items():
        b = np.broadcast_to(beta, (*x.shape[:2], 3))
        out[name + "_cubic"] = correct(beta)
        for k, z in alternatives(x, b, 2):
            if k in ("full", "scan2", "cache2"):
                out[name + "_" + k] = z
    return out


def case(bank, params, record):
    x, y = [v.numpy() for v in bank["train"]]
    feat = design(x)
    target = sensor(feat, *params)[0]
    np.testing.assert_allclose(target, simulate(x, params)[0][:, -1], rtol=0, atol=1e-13)
    fitted, trace = least(feat, y[:, -1, 0].astype(float))
    shared = np.array([float(record["large8_mean_" + k]) for k in NAMES])
    estimates = dict(zip(METHODS, (shared, fitted, params[0]), strict=True))
    out = dict(trace=trace, estimates=np.stack(list(estimates.values())), bend=params[1])
    for name, beta in estimates.items():
        out["training_" + name] = sensor(feat, beta)[0]
    require((out["estimates"][0, 0] == 0) == (record["rank"] == "2"), "Unexpected fitted rank")
    summary = []
    for scale, x, lengths in [
        (s, bank[s][0].numpy().astype(float), (16,) if s == "nominal" else (2, 4, 8, 16))
        for s in ("nominal", "small16", "large16")
    ] + list(commands()):
        label = scale.removesuffix("16") if scale in ("small16", "large16") else scale
        truth = simulate(x, params)[0]
        data = forecasts(x, estimates)
        if not params[1]:
            np.testing.assert_allclose(truth, data["privileged_full"], atol=5e-8, rtol=0)
        out.update({scale + "_" + k: v for k, v in dict(x=x, truth=truth, **data).items()})
        for n in lengths:
            split = label + str(n)
            if scale in ("nominal", "small16", "large16"):
                original = bank["nominal" if scale == "nominal" else split]
                np.testing.assert_array_equal(original[0].numpy(), x[:, :n])
                np.testing.assert_array_equal(
                    original[1].numpy()[..., 0], truth[:, :n].astype(np.float32)
                )
            goal = truth[:, n - 1]
            for name, beta in estimates.items():
                full = data[name + "_full"][:, n - 1]
                if name == "shared" and split in ("small8", "large8", "large16"):
                    np.testing.assert_allclose(
                        rms(full - goal), float(record[split + "_double"]), rtol=0, atol=1e-8
                    )
                for rule in ("full", "nominal", "scan2", "cache2", "quadratic", "fixed", "cubic"):
                    pred = data[rule if rule in data else name + "_" + rule][:, n - 1]
                    summary.append(
                        dict(
                            scale=label,
                            n=n,
                            fit=name,
                            rule=rule,
                            terminal=rms(pred - goal),
                            discrepancy=rms(pred - full),
                            zero=rms(goal),
                        )
                    )
    require(all(np.isfinite(v).all() for v in out.values()), "Invalid trajectory")
    return out, summary


def run():
    configure()
    dest = OUT / "phase_fitted"
    raw = ROOT / "results/local/phase_fitted/raw"
    raw.mkdir(parents=True)
    dest.mkdir()
    scores, fits = [], []
    studies, files = {}, {}
    sources = {
        p: file_hash(ROOT / p)
        for p in (
            "scripts/phase_fitted.py",
            "notes/phase_fitted.md",
            "phasecorrect/__init__.py",
            "interference/__init__.py",
            "scripts/interference_scores.py",
            "scripts/interference_depth.py",
            "scripts/exposure_contrasts.py",
            "exchange/__init__.py",
        )
    }
    with installed(), TemporaryDirectory() as temp:
        for law, study in STUDIES.items():
            folder = OUT / study
            report = folder / "report"
            cfg = json.loads((folder / "plan.json").read_text())["config"]
            identity = studies[study] = index(report)["id"]
            trials = dict(rows(report / "trials.csv"))
            exports = OUT / (study + "_scores")
            measured = dict(load(exports, identity))
            sources[str((exports / "scores.csv").relative_to(ROOT))] = file_hash(
                exports / "scores.csv"
            )
            tr = cfg["training"]
            for task in cfg["tasks"]:
                for seed in cfg["seeds"]:
                    bank = TASKS[task].batches(
                        seed,
                        cfg["eval_size"],
                        tr["steps"] * tr["batch_size"],
                        case_seed=cfg["case_seed"],
                    )
                    data = put_data(Path(temp), bank)
                    for m in cfg["models"]:
                        trial = digest([identity, f"{task}/{seed}/{m}", data])
                        require(
                            trials[task, m, seed]["trial"]
                            == measured[task, m, seed]["trial"]
                            == trial,
                            "Different trials",
                        )
                    record = measured[task, "shared", seed]
                    values, block = case(bank, parameters(law, seed), record)
                    tags = dict(law=law, design=task.split("_")[-1], seed=seed)
                    scores.extend(tags | r for r in block)
                    for i, name in enumerate(METHODS):
                        fits.append(
                            tags
                            | dict(
                                fit=name,
                                trial=record["trial"],
                                bank=digest(data),
                                nfev=len(values["trace"]),
                                bend=values["bend"],
                                **dict(zip(NAMES, values["estimates"][i], strict=True)),
                            )
                        )
                    path = raw / f"{task}-{seed}.npz"
                    np.savez_compressed(path, **values)
                    files["raw/" + path.name] = file_hash(path)
                    print(task, seed, len(scores), flush=True)
    require(len(fits) == 288 and len(scores) == 288 * 37 * 7, "Wrong coverage")
    for name, table in (("scores.csv", scores), ("fits.csv", fits)):
        write_csv(dest / name, table)
        files[name] = file_hash(dest / name)
    write_json(dest / "manifest.json", dict(studies=studies, sources=sources, files=files))


if __name__ == "__main__":
    run()
