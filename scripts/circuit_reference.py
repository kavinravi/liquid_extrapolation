"""Finite-memory and autoregressive references on the Silverbox estimation data."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from scripts.compare import write_csv
from silverbox.evaluate import STARTS, TRAIN, PERIOD, Y_SCALE, SHA, encode, training, windows
from study.run import file_hash

METHODS = ("fir64", "poly64", "arx", "narx")


def lags(x, k):
    return np.lib.stride_tricks.sliding_window_view(x, k, axis=-1)


def fit(u, y, kind):
    """Use whole training records. Never let a tapped delay cross a boundary."""
    if u.shape != y.shape or u.ndim != 2 or kind not in METHODS:
        raise ValueError("Bad reference input")
    k = 64 if kind.endswith("64") else 8
    taps = lags(u, k)
    features = [taps]
    if kind == "poly64":
        features.extend([taps**2, taps**3])
    if kind in ("arx", "narx"):
        past = lags(y, k)[..., :-1]
        features.append(past)
        if kind == "narx":
            features.append(past**3)
    features.append(np.ones((*taps.shape[:2], 1)))
    x = np.concatenate(features, axis=-1)
    x = x.reshape(-1, x.shape[-1])
    target = y[:, k - 1 :].reshape(-1)
    gram = x.T @ x
    penalty = np.eye(len(gram)) * gram.diagonal().mean() * 1e-6
    penalty[-1, -1] = 0
    coef = np.linalg.solve(gram + penalty, x.T @ target)
    return coef, x @ coef


def simulate(u, coef, kind):
    """No measured outputs, including during warmup."""
    if kind not in METHODS or u.ndim != 2:
        raise ValueError("Bad reference sequence")
    k = 64 if kind.endswith("64") else 8
    taps = lags(np.pad(u, ((0, 0), (k - 1, 0))), k)
    response = taps @ coef[:k] + coef[-1]
    if kind == "poly64":
        response += taps**2 @ coef[k : 2 * k] + taps**3 @ coef[2 * k : 3 * k]
    if kind in ("arx", "narx"):
        hist = np.zeros((len(u), u.shape[1] + k - 1))
        with np.errstate(over="ignore", invalid="ignore"):
            for i in range(u.shape[1]):
                prev = hist[:, i : i + k - 1]
                response[:, i] += prev @ coef[k : 2 * k - 1]
                if kind == "narx":
                    response[:, i] += prev**3 @ coef[2 * k - 1 : -1]
                hist[:, i + k - 1] = response[:, i]
    return response


def train_data(record):
    blocks = record[np.array(STARTS)[:, None] - TRAIN.start + np.arange(PERIOD)]
    u, y = encode(blocks)
    return u[..., 0].numpy().astype(np.float64), y[..., 0].numpy().astype(np.float64)


def run(root):
    root.mkdir(parents=True, exist_ok=False)
    record = training(os.environ["SILVERBOX_ZIP"])
    u, y = train_data(record)
    bank = windows(record, 0, 0, 60)
    output = dict(u=u, y=y)
    rows = []
    for model in METHODS:
        coef, pred = fit(u, y, model)
        output[model + "_coef"] = coef
        output[model + "_training"] = pred
        for key, (x, target) in bank.items():
            z = simulate(x[..., 0].double().numpy(), coef, model)
            label = target[..., 0].double().numpy()
            output[key + "_x"] = x.numpy()
            output[key + "_y"] = label
            output[model + "_" + key] = z
            error = (z[:, 32:] - label[:, 32:]) * Y_SCALE
            ok = bool(np.isfinite(error).all())
            rows.append(
                dict(
                    model=model,
                    split=key,
                    parameters=len(coef),
                    finite=ok,
                    volts=np.sqrt(np.mean(error**2)) if ok else None,
                )
            )
    np.savez_compressed(root / "arrays.npz", **output)
    write_csv(root / "references.csv", rows)
    hashes = {f: file_hash(root / f) for f in ("arrays.npz", "references.csv")}
    hashes.update(archive=SHA, source=file_hash(Path(__file__)))
    (root / "references.json").write_text(json.dumps(hashes, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(**vars(p.parse_args()))
