"""Choose one of two Transformer sublayers from the first 2048 training histories."""

import argparse
import csv
import hashlib
from collections import Counter
from itertools import product

import numpy as np

from harness import TASKS
from harness.plan import load_config
from harness.storage import require
from scripts.compare import write_csv
from scripts.sweep_audit import tasks
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash

STUDIES = ("schedule_confirm_a", "schedule_confirm_b", "chain_a", "chain_b")
PILOTS = ("memory_pilot", "plant_pilot", "schedule_pilot")
SIZE = 2048
LAGS = 16


def response(x, y):
    require(
        len(x) == len(y) == SIZE and y.shape[1:] == (24, 1), "Expected full calibration"
    )
    u = x[:, :, 1].numpy().astype(float)
    v = y[:, :, 0].numpy().astype(float)
    u -= u.mean(0)
    v -= v.mean(0)
    lag = np.lib.stride_tricks.sliding_window_view(
        np.pad(u, ((0, 0), (LAGS - 1, 0))), LAGS, axis=1
    )
    mat = lag[:, :, ::-1].reshape(-1, LAGS)
    return np.linalg.solve(mat.T @ mat, mat.T @ v.ravel())


def choose(f):
    require(f.shape == (LAGS,) and np.isfinite(f).all(), "Invalid response")
    return (
        "liquid"
        if f[0] > 0 and f[1] > 1.25 * f[0] and f.min() >= -0.1 * f.max()
        else "swiglu"
    )


def decisions(name):
    src = ROOT / f"configs/{name}.json"
    prefix = name.split("_")[0]
    first = {
        "schedule": "schedule_",
        "plant": "plant_",
        "memory": "mixsensor_",
        "chain": "responsecurve_",
    }[prefix]
    with tasks(first):
        cfg = load_config(src)
        digest = file_hash(src)
        train = cfg["training"]
        n = train["steps"] * train["batch_size"]
        for task, seed in product(cfg["tasks"], cfg["seeds"]):
            if task.endswith("_visible"):
                continue
            t = TASKS[task]
            require(t.output_dim == 1 and t.input_dim in (3, 4), "Unknown signal")
            x, y = (
                v[:SIZE]
                for v in t.batches(seed, 4, n, case_seed=cfg["case_seed"])["train"]
            )
            f = response(x, y)
            h = hashlib.sha256(x.numpy().tobytes())
            h.update(y.numpy().tobytes())
            yield dict(
                study=name,
                task=task,
                seed=seed,
                choice=choose(f),
                **{f"h{i}": v for i, v in enumerate(f)},
                ratio=f[1] / f[0],
                minimum=f.min() / f.max(),
                sample=h.hexdigest(),
                config=digest,
            )


def run(record, pilots):
    path = OUT / ("response_pilots.csv" if pilots else "response_predictions.csv")
    require(path.exists() != record, "Choose --record only for the initial calculation")
    rows = []
    for name in PILOTS if pilots else STUDIES:
        group = list(decisions(name))
        print(name, len(group), Counter(r["choice"] for r in group), flush=True)
        rows.extend(group)
    require(len(rows) == (116 if pilots else 768), "Incomplete study")
    if record:
        write_csv(path, rows)
    else:
        with path.open() as f:
            require(
                list(csv.DictReader(f))
                == [{k: str(v) for k, v in r.items()} for r in rows],
                "Changed decision or evidence",
            )
    print(path, file_hash(path))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", action="store_true")
    p.add_argument("--pilots", action="store_true")
    run(**vars(p.parse_args()))
