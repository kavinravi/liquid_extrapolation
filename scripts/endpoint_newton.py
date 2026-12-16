"""Reference nonlinear least squares using the exact continuous variational equation."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from numpy.polynomial.legendre import leggauss
from scipy.integrate import solve_ivp

import torus
from harness.storage import require
from scripts import endpoint as e, endpoint_fit as fit, endpoint_grid as g, torus_scores
from scripts.endpoint_pilot import PARENT, SEED
from scripts.endpoint_study import Archive, evaluate
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import configure, file_hash


def tangent(x, t, beta, band=4, nodes=96):
    wave = e.waves(band)
    mats = [g.real_matrix(beta)]
    for k in wave.T:
        mats.append(g.real_matrix(2j * np.pi * k[:, None] * beta))
    matrices = torch.cat(mats)
    init = np.column_stack((x, np.broadcast_to(np.eye(2).ravel(), (len(x), 4))))

    def rhs(_, state):
        z = state.reshape(-1, 6)
        val = g.velocity(z[:, :2], matrices)
        v = val[:, :2]
        v[:, 0] += 1
        grad = val[:, 2:].reshape(-1, 2, 2).transpose(0, 2, 1)
        dj = grad @ z[:, 2:].reshape(-1, 2, 2)
        return (t[:, None] * np.column_stack((v, dj.reshape(-1, 4)))).ravel()

    s, w = leggauss(nodes)
    sol = solve_ivp(
        rhs,
        (0, 1),
        init.ravel(),
        t_eval=np.r_[0.5 * (1 + s), 1.0],
        method="DOP853",
        rtol=2e-10,
        atol=2e-11,
    )
    require(sol.success, sol.message)
    p = sol.y.T.reshape(nodes + 1, -1, 6)
    pred = p[-1, :, :2] - x
    pred[:, 0] -= t
    J = p[:, :, 2:].reshape(nodes + 1, -1, 2, 2)
    factor = (J[-1] @ np.linalg.inv(J[:-1])) * ((w[:, None] / 2) * t)[..., None, None]
    phi = np.exp(2j * np.pi * (p[:-1, :, :2] @ wave.T))
    D = np.einsum("tnoi,tnk->noki", factor, phi)
    return pred, D.reshape(x.size, beta.size), sol.nfev


def step(x, t, y, beta):
    pred, A, calls = tangent(x, t, beta)
    error = y - pred
    delta, _, rank, sv = np.linalg.lstsq(A, error.ravel(), rcond=1e-9)
    delta = delta.reshape(beta.shape)
    np.testing.assert_allclose(delta, delta[::-1].conj(), rtol=1e-9, atol=1e-10)
    delta = (delta + delta[::-1].conj()) / 2
    raw = dict(base=pred, sv=sv, delta=delta)
    accepted = 0.0
    proposal = beta
    for j in range(6):
        alpha = 0.5**j
        candidate = beta + alpha * delta
        candidate /= max(1.0, np.linalg.norm(candidate))
        trial, n = g.simulate(x, t, g.real_matrix(candidate))
        raw[f"trial{j}"] = trial
        calls += n
        if np.linalg.norm(y - trial) < np.linalg.norm(error):
            proposal = candidate
            accepted = alpha
            break
    row = dict(
        rank=rank,
        condition=sv[0] / sv[-1],
        alpha=accepted,
        calls=calls,
        train_rmse=np.sqrt(np.mean(error**2)),
    )
    return proposal, row, raw


def tighter(task, seed, q):
    _, family, drift = task.split("_")
    law = torus.system(seed, family, drift)
    x = np.tile(q["x"].numpy(), (4, 1))
    t = q["t"].numpy().ravel()
    dims = q["goal"].shape
    independent = torus_scores.reference(x, t, law)
    if family == "shear":
        truth = torus.analytic(x, t, law)
        np.testing.assert_allclose(truth, independent, rtol=0, atol=1e-10)
    else:
        truth = independent
    scaled = torus.integrate(x, t, law, 2e-12)
    tight = truth.reshape(dims)
    return dict(tight=tight, independent=independent.reshape(dims), scaled=scaled.reshape(dims))


def precision(beta, q, truth, pred):
    x = np.tile(q["x"].numpy(), (4, 1))
    t = q["t"].numpy().ravel()
    answer, _ = g.simulate(x, t, g.real_matrix(beta), 2e-12)
    answer = answer.reshape(pred.shape)
    row = dict(
        solver_max=np.max(np.abs(answer - pred)),
        goal_max=np.max(np.abs(truth["tight"] - q["goal"].numpy())),
        scaled_max=np.max(np.abs(truth["tight"] - truth["scaled"])),
    )
    for i, key in enumerate(fit.fo.TIMES):
        row["tight_" + key] = np.sqrt(np.mean((answer[i] - truth["tight"][i]) ** 2))
        row["original_" + key] = np.sqrt(np.mean((pred[i] - q["goal"].numpy()[i]) ** 2))
    return row, answer


def run(replay):
    configure()
    tasks, keys, x, t, y = fit.inputs(PARENT, SEED)
    parent = "endpoint_correction"
    prior = OUT / parent / "manifest.json"
    meta = json.loads(prior.read_text())

    def load(key):
        key = "raw/" + key + ".npz"
        p = fit.LOCAL / parent / key
        require(
            keys == meta["train"] and file_hash(p) == meta["files"][key], "Initialization changed"
        )
        return np.load(p)

    with load("setup") as data:
        samples = data["samples"][7::16]
        drift = data["drift"]
    require(len(samples) == 512, "Wrong subsample")
    arch = Archive("endpoint_newton", replay)
    arch.save("samples", indices=samples)
    rows, checks = [], []
    for j, task in enumerate(tasks):
        cols = slice(2 * j, 2 * j + 2)
        q = fit.queries(PARENT, SEED, task)
        truth = tighter(task, SEED, q)
        arch.save(task, **truth)
        with load(task) as data:
            initial = data["initial"]
        with load(task + "-project-4") as data:
            check, answer = precision(data["beta"], q, truth, data["accurate"])
            checks.append(dict(task=task, method="project", seed=SEED) | check)
            arch.save(task + "-project", answer=answer)
        for method in ("weak", "drift"):
            beta = initial.copy()
            if method == "drift":
                beta.fill(0)
                beta[len(beta) // 2] = drift[cols]
            cfg = dict(task=task, method=method, seed=SEED, train=keys[task])
            for i in range(5):
                row, raw = evaluate(beta, q)
                if i < 4:
                    start = time.perf_counter()
                    beta, update, trace = step(x[samples], t[samples], y[samples, cols], beta)
                    row.update(update, update_s=time.perf_counter() - start)
                    raw.update(trace)
                else:
                    check, answer = precision(beta, q, truth, raw["accurate"])
                    checks.append(dict(task=task, method=method, seed=SEED) | check)
                    raw.update(answer=answer)
                arch.save(f"{task}-{method}-{i}", **raw)
                rows.append(cfg | dict(iteration=i) | row)
            print(task, method, len(rows), flush=True)
    require(len(rows) == 80 and len(checks) == 24, "Missing estimates")
    arch.finish(
        dict(scores=rows, precision=checks),
        [
            Path(__file__),
            ROOT / "scripts/endpoint_pilot.py",
            ROOT / "notes/endpoint_newton.md",
            Path(torus.__file__),
            Path(torus_scores.__file__),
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
