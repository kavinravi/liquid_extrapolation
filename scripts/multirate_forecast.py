"""Make and hash causal forecasts before opening the test output columns."""

import json
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import solve

from harness import TASKS, build_model
from multirate import HISTORY, RECORDS, development, encode, installed, validation_ends
from scripts.alias_scores import rms
from scripts.compare import write_csv
from scripts.resumed_study import load_resumed
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import configure, file_hash, write_json

DEST = ROOT / "results/local/multirate_forecast"
REPLAY = OUT / "multirate/replay.json"
LAMBDAS = (1e-1, 1e-3, 1e-5, 1e-7)


def past(u, t, endpoint=None):
    """At time t the last known command has index t - 1, even for hypothetical endpoints."""
    endpoint = t if endpoint is None else endpoint
    if t.min() < HISTORY or t.max() > len(u) or endpoint.min() < HISTORY:
        raise ValueError("Invalid sampling bounds")
    return u[np.minimum(endpoint[:, None] + np.arange(-HISTORY, 0), t[:, None] - 1)]


def predictions(predict, u, t, k, block):
    out = {"shift": predict(past(u, t))}
    if block:
        start = t - t % k
        a, b, c = (predict(past(u, t, start + j * k)) for j in range(3))
        r = (t % k) / k
        linear = a + r * (b - a)
        out.update(left=a, linear=linear, quadratic=linear + r * (r - 1) / 2 * (c - 2 * b + a))
        for y in out.values():
            np.testing.assert_allclose(out["shift"][r == 0], y[r == 0], rtol=0, atol=1e-6)
    return out


def geometry(x, z):
    """Worst gain for a unit Euclidean perturbation of the vector of training labels."""
    a, b = (np.column_stack((np.ones(len(v)), v)) for v in (x, z))
    _, s, vh = np.linalg.svd(a, full_matrices=False)
    rank = int((s > max(a.shape) * np.finfo(float).eps * s[0]).sum())
    coords = b @ vh[:rank].T
    defect = np.linalg.norm(b - coords @ vh[:rank], axis=1)
    gain = np.linalg.norm(coords / s[:rank], axis=1)
    return s, rank, defect, gain


def kernels(x, z):
    xz = z @ x.T / HISTORY
    yield "fir", xz
    yield "polynomial", xz + z**2 @ (x**2).T / HISTORY + z**3 @ (x**3).T / HISTORY
    yield "quadratic", (1 + xz) ** 2
    dist = (z**2).mean(1)[:, None] + (x**2).mean(1)[None, :] - 2 * xz
    yield "gaussian", np.exp(-0.5 * dist)


def references(x, y, query, y_valid):
    n = len(y)
    yield "mean", 0.0, True, np.zeros(len(query))
    for model, kernel in kernels(x, np.vstack((x, query))):
        kernel /= kernel[:n].trace() / n
        gram = kernel[:n]
        estimates = []
        for reg in LAMBDAS:
            weights = solve(gram + reg * n * np.eye(n), y - y.mean(), assume_a="pos")
            estimates.append(kernel[n:] @ weights + y.mean())
        best = np.argmin([rms(a[: len(y_valid)] - y_valid) for a in estimates])
        for i, pred in enumerate(estimates):
            yield model, LAMBDAS[i], i == best, pred


def lock(folder, **fields):
    write_json(
        folder / "manifest.json",
        {
            **fields,
            "files": {
                str(p.relative_to(folder)): file_hash(p)
                for p in sorted(folder.rglob("*"))
                if p.is_file() and p.name != "manifest.json"
            },
        },
    )


@torch.inference_mode()
def run():
    configure()
    root, meta, records, previous = load_resumed("multirate")
    replay = json.loads(REPLAY.read_text())["records"]
    if (
        previous
        or len(records) != 384
        or len(replay) != len(records)
        or any(
            r["max_abs"]
            or r["flips"]
            or "check_error" in r
            or not r["checks"]
            or r["study"] != meta["identity"]
            for r in replay
        )
    ):
        raise ValueError("Require all original fits and exact replay")
    cfg = meta["config"]
    checks = {r["key"]: r["record"] for r in replay}
    raw = DEST / "raw"
    raw.mkdir(parents=True, exist_ok=False)
    inventory, spectrum, gains = [], [], []
    for name in cfg["tasks"]:
        task = TASKS[name]
        k = task.stride
        u, y, center, scale = development(task.series(), k)
        train = np.arange(HISTORY, 3 * len(u) // 5 + 1, k)
        valid = validation_ends(len(u), k)
        test = np.arange(4 * len(u) // 5 + 1, len(u))
        x, y_train = past(u, train), y[train // k - 1]
        vx, vy = past(u, valid), y[valid // k - 1]
        zx = past(u, test)
        s, rank, defect, gain = geometry(x, zx)
        spectrum.extend(dict(task=name, rank=rank, index=i, sigma=v) for i, v in enumerate(s, 1))
        for phase in range(k):
            mask = test % k == phase
            gains.append(
                dict(
                    task=name,
                    phase=phase,
                    rows=len(x),
                    rank=rank,
                    max_defect=defect[mask].max(),
                    mean=gain[mask].mean(),
                    median=np.median(gain[mask]),
                    peak=gain[mask].max(),
                )
            )
        np.savez_compressed(
            raw / f"{name}.npz",
            u=u,
            y=y,
            center=center,
            scale=scale,
            test=test,
            train=train,
            valid=valid,
            gain=gain,
            defect=defect,
        )

        def save(model, seed, reg, selected, validation, forecast):
            key = f"{name}-{seed}-{model}-{reg}.npz"
            if any(v.shape != test.shape or not np.isfinite(v).all() for v in forecast.values()):
                raise ValueError("Invalid forecast")
            if validation.shape != vy.shape or not np.isfinite(validation).all():
                raise ValueError("Invalid validation series")
            val = rms(validation - vy)
            inventory.append(
                dict(
                    task=name,
                    model=model,
                    seed=seed,
                    penalty=reg,
                    chosen=bool(selected),
                    qualified=val < 0.5 * rms(vy),
                    validation_rmse=val * scale,
                    file=key,
                )
            )
            np.savez_compressed(
                raw / key,
                validation=validation * scale + center,
                **{rule: a * scale + center for rule, a in forecast.items()},
            )

        for model, reg, chosen, arr in references(x, y_train, np.vstack((vx, zx)), vy):
            save(model, 0, reg, chosen, arr[: len(vy)], {"shift": arr[len(vy) :]})

        def predict(windows):
            return (
                torch.cat([net(part)[:, -1, 0] for part in encode(windows, k).split(128)])
                .double()
                .numpy()
            )

        for seed in cfg["seeds"]:
            for model, spec in cfg["models"].items():
                key = f"{name}/{seed}/{model}"
                folder = root / "trials" / key / "attempt-001"
                if file_hash(folder / "record.json") != checks[key]:
                    raise ValueError("Record mismatch")
                net = build_model(task, spec, cfg["training"]["width"]).eval()
                net.load_state_dict(
                    torch.load(folder / "weights.pt", weights_only=True, map_location="cpu")
                )
                val = predict(vx)
                with np.load(folder / "predictions.npz") as data:
                    np.testing.assert_array_equal(val, data["id"][:, -1, 0])
                forecast = predictions(predict, u, test, k, model.startswith("block_"))
                save(model, seed, 0, True, val, forecast)
                if inventory[-1]["qualified"] != records[key]["id_ok"]:
                    raise ValueError("Qualification changed")
        print(name, len(inventory), flush=True)
    for file, data in (("inventory", inventory), ("spectrum", spectrum), ("gain", gains)):
        write_csv(DEST / f"{file}.csv", data)
    files = [
        Path(__file__),
        ROOT / "scripts/multirate_scores.py",
        ROOT / "scripts/resumed_study.py",
        ROOT / "scripts/compare.py",
        ROOT / "scripts/alias_scores.py",
    ]
    lock(
        DEST,
        study=meta["identity"],
        replay=file_hash(REPLAY),
        archives=RECORDS,
        sources={str(p.relative_to(ROOT)): file_hash(p) for p in files},
    )


if __name__ == "__main__":
    with installed():
        run()
