"""Estimate two phases and a rate from the common two-position calibration records."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.optimize import least_squares

from exchange import NOISE, coefficients, installed, simulate
from harness import TASKS
from harness.plan import digest
from harness.storage import require
from scripts.compare import write_csv
from scripts.exchange_contrasts import STUDIES
from scripts.exchange_scores import CLOCKS, rms
from scripts.exposure_contrasts import rows
from scripts.sweep_summary import OUT, index
from src.pilot import ROOT
from study.run import file_hash, put_data, write_json


def positions(x, params):
    offset = params[:2]
    first = x[:, 0, 3].astype(int)
    switch = (first != x[:, 1, 3]).astype(float)
    ix = np.arange(len(x))
    alpha, beta = x[ix, 0, first], x[ix, 0, 1 - first]
    u, v = offset[first], offset[1 - first]
    e = np.sin((1 - x[:, 0, 5]) * np.pi / 2)
    r = np.sqrt(1 - e * e)
    a = np.where(switch, r, 1.0)
    t = x[:, 1, 4] * x[:, 1, 5] * (np.pi / 2)
    U = alpha + 2 * beta + u
    V = (1 + switch) * alpha + 3 * beta + 2 * u + switch * v
    W = (1 + switch) * alpha + beta + switch * u
    slope = t * a * (a * a - 1)
    angle = t * a + params[2] * slope
    c, s = np.cos(angle), np.sin(angle)
    y = np.stack((r * np.cos(U), r * s * np.cos(V) - e * a * c * np.cos(W)), 1)
    J = np.zeros((*y.shape, 3))
    J[ix, 0, first] = -r * np.sin(U)
    J[ix, 1, first] = -2 * r * s * np.sin(V) + switch * e * a * c * np.sin(W)
    J[ix, 1, 1 - first] = -switch * r * s * np.sin(V)
    J[:, 1, 2] = slope * (r * c * np.cos(V) + e * a * s * np.cos(W))
    return y, J


def estimate(x, y):
    n = 2 if np.all(x[:, 0, 5] == 1) else 3
    log = []

    def residual(z):
        nonlocal jac
        p = np.zeros(3)
        p[:n] = z
        pred, J = positions(x, p)
        jac = J.reshape(-1, 3)[:, :n]
        err = (pred - y).ravel()
        log.append([*p, np.mean(err**2), np.linalg.norm(jac.T @ err)])
        return err

    jac = None
    bound = np.array([0.5, 0.5, 1])[:n]

    # Re-evaluate the Jacobian on a new accepted point if the optimizer requests it.
    def derivative(z):
        if not np.array_equal(z, log[-1][:n]):
            residual(z)
        return jac

    result = least_squares(
        residual,
        np.zeros(n),
        jac=derivative,
        bounds=(-bound, bound),
        x_scale="jac",
        ftol=1.0e-12,
        gtol=1.0e-12,
        xtol=1.0e-12,
        max_nfev=64,
    )
    require(result.success, "Fit did not converge")
    residual(result.x)
    cov = np.linalg.inv(jac.T @ jac) * NOISE**2
    return np.array(log[-1][:3]), np.asarray(log), np.sqrt(cov[-1, -1]) if n == 3 else None


def centers(y):
    """Three points in the Euclidean space of positions across test histories."""
    mean = y[0] + (y - y[0]).mean(0)
    distances = ((y[:, None] - y[None, :]) ** 2).sum(-1)
    i, j = np.unravel_index(distances.argmax(), distances.shape)
    center = (y[i] + y[j]) / 2
    # Compare squared sides directly. Rounding a midpoint can split identical endpoints.
    k = 3 - i - j
    if i != j and distances[i, j] < distances[i, k] + distances[j, k]:
        bases = y[1:] - y[0]
        gram = bases @ bases.T
        center = y[0] + np.linalg.solve(gram, np.diag(gram) / 2) @ bases
    return mean, center


def case(task, seed, bank):
    params = coefficients(task.split("_")[1], seed)
    x, y = (t.numpy().astype(float) for t in bank.pop("train"))
    p, log, se = estimate(x, y[..., 0])
    gain = params[1]
    row = dict(
        task=task,
        seed=seed,
        eta0=p[0],
        eta1=p[1],
        gain=p[2],
        true_gain=gain,
        kappa=params[2],
        phase_rms=rms(p[:2] - params[0]),
        gain_error=p[2] - gain,
        se=se,
        mse=log[-1, 3],
        evaluations=len(log) - 1,
    )
    arrays = dict(fit=log)
    for split, (x, y) in bank.items():
        targets = np.stack([simulate(x.numpy(), params, clock=c)[0][:, -1] for c in CLOCKS])
        np.testing.assert_array_equal(targets[0].astype(np.float32), y[:, -1, 0])
        forecasts = np.stack(
            [simulate(x.numpy(), (p[:2], p[2], 0), clock=c)[0][:, -1] for c in CLOCKS]
        )
        if split.startswith("nominal"):
            for group in (targets, forecasts):
                # All controls are one. Discard only the drift verified against that identity.
                np.testing.assert_allclose(group - group[0], 0, atol=1e-10, rtol=0)
                group[:] = group[0]
        mean, center = centers(targets)
        arrays[split] = np.vstack((targets, forecasts, mean, center))
        row[split + "_bayes"] = np.mean((targets - mean) ** 2)
        row[split + "_minimax"] = np.max(np.mean((targets - center) ** 2, axis=1))
        for j, c in enumerate(CLOCKS):
            row[split + "_" + c] = rms(forecasts[j] - targets[j])
    return row, arrays


def run():
    raw = ROOT / "results/local/exchange_reference/raw"
    dest = OUT / "exchange_reference"
    raw.mkdir(parents=True)
    dest.mkdir()
    names = ["exchange_pilot", *STUDIES.values()]
    studies = {}
    scores = []
    files = {}
    with installed(), TemporaryDirectory() as tmp:
        for name in names:
            folder = OUT / name
            cfg = json.loads((folder / "plan.json").read_text())["config"]
            report = folder / "report"
            identity = studies[name] = index(report)["id"]
            trials = dict(rows(report / "trials.csv"))
            fit = cfg["training"]
            for task in cfg["tasks"]:
                print(task, flush=True)
                for seed in cfg["seeds"]:
                    bank = TASKS[task].batches(
                        seed,
                        cfg["eval_size"],
                        fit["batch_size"] * fit["steps"],
                        case_seed=cfg["case_seed"],
                    )
                    data = put_data(Path(tmp), bank)
                    for m in cfg["models"]:
                        trial = digest([identity, f"{task}/{seed}/{m}", data])
                        require(
                            trials[task, m, seed]["trial"] == trial, "Different calibration bank"
                        )
                    score, arrays = case(task, seed, bank)
                    scores.append(score | dict(bank=digest(data)))
                    path = raw / f"{task}-{seed}.npz"
                    np.savez_compressed(path, **arrays)
                    files["raw/" + path.name] = file_hash(path)
    write_csv(dest / "scores.csv", scores)
    files["scores.csv"] = file_hash(dest / "scores.csv")
    sources = {
        p: file_hash(ROOT / p)
        for p in (
            "scripts/exchange_reference.py",
            "scripts/exchange_scores.py",
            "exchange/__init__.py",
            "notes/exchange_reference.md",
        )
    }
    write_json(dest / "manifest.json", dict(studies=studies, sources=sources, files=files))


if __name__ == "__main__":
    run()
