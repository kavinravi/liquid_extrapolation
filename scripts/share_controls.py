"""Matched nonparametric controls using the neural training banks."""

import argparse
import csv
import numpy as np
from scipy.spatial import cKDTree
import torch

from harness import TASKS
from harness.storage import require
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from shares import (
    NOISE,
    SCALE,
    RATIO_SCALE,
    STUDIES,
    TASK_NAMES,
    installed,
    project,
    summarize,
)
from study.run import file_hash

METHODS = ("equal", "scaled", "log", "clean")
SEEDS = tuple(s for r in STUDIES.values() for s in r)
FOLDER = OUT / "private/share"
TABLE = OUT / "share_controls.csv"


def features(x, name, folded):
    if folded:
        x = x.copy()
        x[:, 1] = abs(x[:, 1])
    if name == "log":
        return np.arcsinh(x / NOISE) / 4
    return x * [1.0, 20.0 if name == "scaled" else 1.0]


def predict(bank, name, folded):
    require(name in METHODS, "Unknown neighbor control")
    train, truth = bank["train"]
    obs = train[:, :, 0].numpy().astype(float)
    y = truth[:, 1].numpy().astype(float)
    clean = name == "clean"
    if clean:
        d = y[:, 1] / SCALE
        c = d / (y[:, 4] / RATIO_SCALE)
        require(np.all(c > 0), "Missing common level")
        obs = np.column_stack((c, d))
    x = features(obs, name, folded)
    if not folded:
        x = np.concatenate((x, x * [1, -1]))
        y = np.concatenate((y, -y))
    k = 256 if clean else 64
    require(len(y) >= k, "Insufficient bank")
    search = cKDTree(x)
    forecasts = {}
    for g, (inputs, _) in bank.items():
        if g == "train":
            continue
        a = inputs[:, :, 0].numpy().astype(float)
        dist, idx = search.query(features(a, name, folded), k=k, workers=1)
        if clean:
            q = dist**2
            w = np.exp((q[:, :1] - q) / (2 * NOISE**2))
            f = np.einsum("ijk,ij->ik", y[idx], w / w.sum(axis=1, keepdims=True))
        else:
            f = y[idx].mean(1)
        if folded:
            f = f * np.sign(a[:, 1:])
        if g != "id":
            f = project(torch.from_numpy(f)).numpy()
        require(np.isfinite(f).all(), "Invalid forecasts")
        forecasts[g] = np.stack([np.zeros_like(f), f], 1)
    return forecasts


def main(record):
    if record:
        require(not TABLE.exists(), "Results exist")
        FOLDER.mkdir()
    rows = []
    with installed():
        for seed in SEEDS:
            for task in TASK_NAMES:
                bank = TASKS[task].batches(seed, 8192, 65536)
                targets = {k: y.numpy() for k, (_, y) in bank.items() if k != "train"}
                for name in METHODS:
                    model = task.split("_")[1] + "_neighbors_" + name
                    raw = predict(bank, name, task == "share_folded")
                    scores = summarize(raw, targets)
                    path = FOLDER / f"{seed}_{model}.npz"
                    if record:
                        with path.open("xb") as f:
                            np.savez(f, **raw)
                    with np.load(path, allow_pickle=False) as saved:
                        require(set(saved) == set(raw), "Missing predictions")
                        for k, v in raw.items():
                            np.testing.assert_array_equal(v, saved[k], strict=True)
                    rows.append(
                        dict(
                            model=model,
                            seed=seed,
                            **{
                                g + "_" + k: v
                                for g, r in scores.items()
                                for k, v in r.items()
                            },
                            sha256=file_hash(path),
                        )
                    )
            print(seed, len(rows), flush=True)
    if record:
        write_csv(TABLE, rows)
    with TABLE.open() as f:
        for a, b in zip(csv.DictReader(f), rows, strict=True):
            require(
                a == {k: str(v) for k, v in b.items()}, "Different numerical result"
            )
    print(len(rows), file_hash(TABLE))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    main(parser.parse_args().record)
