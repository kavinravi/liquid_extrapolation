"""Forecast the three early levels using the same supervised data as the networks."""

import argparse
import csv

import numpy as np
from scipy.spatial import cKDTree

from harness import TASKS
from harness.storage import require
from joint import STUDIES, installed, summarize
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from study.run import file_hash

CONTROLS = ("product", "neighbors")
SEEDS = tuple(s for v in STUDIES.values() for s in v)
FOLDER = OUT / "private/joint"
TABLE = OUT / "joint_controls.csv"


def product(x):
    common, d = x.T
    return np.column_stack([d, d * common, d * np.abs(d)])


def predict(bank):
    train, truth = bank["train"]
    pair = train[:, :, 0].numpy().astype(float)
    x = np.concatenate((pair, pair * [1, -1]))
    labels = truth[:, 1].numpy().astype(float)
    y = np.concatenate((labels, -labels))
    coef = np.linalg.lstsq(product(x), y, rcond=None)[0]
    tree = cKDTree(x)
    raw = {m: {} for m in CONTROLS}
    for g, (inputs, _) in bank.items():
        if g == "train":
            continue
        z = inputs[:, :, 0].numpy().astype(float)
        _, idx = tree.query(z, k=64, workers=1)
        for m, f in zip(CONTROLS, (product(z) @ coef, y[idx].mean(1)), strict=True):
            if g != "id":
                f[:, 2] = f[:, 1] + 16 * (f[:, 1] - f[:, 2])
            require(np.isfinite(f).all(), "Invalid control")
            raw[m][g] = np.stack([np.zeros_like(f), f], 1)
    return raw


def reference(seed):
    bank = TASKS["joint_levels"].batches(seed, 8192, 65536)
    targets = {k: y.numpy() for k, (_, y) in bank.items() if k != "train"}
    for m, raw in predict(bank).items():
        scores = summarize(raw, targets)
        yield (
            dict(
                model=m,
                seed=seed,
                **{g + "_" + k: v for g, s in scores.items() for k, v in s.items()},
            ),
            raw,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", action="store_true")
    record = p.parse_args().record
    if record:
        require(not TABLE.exists(), "Already recorded")
        FOLDER.mkdir()
    rows = []
    with installed():
        for seed in SEEDS:
            for entry, raw in reference(seed):
                f = FOLDER / f"{seed}_{entry['model']}.npz"
                if record:
                    with f.open("xb") as stream:
                        np.savez(stream, **raw)
                with np.load(f, allow_pickle=False) as values:
                    require(set(raw) == set(values), "Missing forecast")
                    for k, q in raw.items():
                        np.testing.assert_array_equal(q, values[k], strict=True)
                rows.append(entry | dict(sha256=file_hash(f)))
    if record:
        write_csv(TABLE, rows)
    with TABLE.open() as f:
        for row, entry in zip(csv.DictReader(f), rows, strict=True):
            require(row == {k: str(v) for k, v in entry.items()}, "Different score")
    print(len(rows), file_hash(TABLE))


if __name__ == "__main__":
    main()
