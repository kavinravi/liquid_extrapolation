"""Apply the untouched pilot weights to unlabeled synthetic device calibrations on ML2."""

import argparse
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from capacitance import installed
from harness import TASKS, build_model
from harness.plan import digest, source_hashes
from harness.storage import require, read_manifest
from scripts.charge_export import NAME
from scripts.retro_verify import record
from scripts.varactor import COUNT, CONDITIONS, TIMES, features
from study.run import configure, file_hash

SUPPORT_HASH = "78c7d5023d896ec75a98832e6a4e358cbd9e7c0fd35173095ad51d01f35e55b9"


def sources():
    return {
        f: file_hash(Path(__file__).with_name(f + ".py"))
        for f in ("charge_export", "varactor", "varactor_export", "retro_verify")
    }


@torch.inference_mode()
def predict(model, x):
    return (
        torch.cat([model(v)[:, -1, 0] for v in x.split(512)])
        .reshape(len(CONDITIONS), -1, 2, len(TIMES))
        .numpy()
    )


def extract(path, support, out, save):
    meta = read_manifest(path)
    cfg = meta["config"]
    require(
        meta["sources"] == source_hashes(cfg) and file_hash(support) == SUPPORT_HASH,
        "Unregistered study or support",
    )
    x = torch.from_numpy(
        np.concatenate([features(v) for v in np.load(support, allow_pickle=False)])
    )
    scores, rows, times = [], [], []
    for task, seed in product(cfg["tasks"], cfg["seeds"]):
        start = perf_counter()
        for name, spec in cfg["models"].items():
            key = f"{task}/{seed}/{name}"
            r, folder = record(path, meta["identity"], key)
            net = build_model(TASKS[task], spec, cfg["training"]["width"]).eval()
            net.load_state_dict(
                torch.load(folder / "weights.pt", weights_only=True, map_location="cpu")
            )
            y = predict(net, x)
            require(
                y.shape == (len(CONDITIONS), COUNT, 2, len(TIMES))
                and y.dtype == np.float32
                and np.isfinite(y).all(),
                "Invalid response",
            )
            scores.append(y)
            rows.append([key, r["trial"]])
        times.append(perf_counter() - start)
        print(seed, len(scores), round(times[-1], 2), flush=True)
    y = np.stack(scores)
    file = out / "varactor.npy"
    if save:
        with file.open("xb") as f:
            np.save(f, y, allow_pickle=False)
    np.testing.assert_array_equal(np.load(file, allow_pickle=False), y, strict=True)
    info = dict(
        study=meta["identity"],
        rows=rows,
        keys=digest(rows),
        file=file_hash(file),
        support=file_hash(support),
        sources=sources(),
    )
    log = file.with_suffix(".json")
    if save:
        with log.open("x") as f:
            json.dump(info | dict(seconds=times), f, allow_nan=False)
    other = json.loads(log.read_text())
    seconds = other.pop("seconds")
    require(
        info == other and len(seconds) == len(times) and min(seconds) > 0,
        "Different measurements",
    )
    print(y.shape, file_hash(log), file_hash(file))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("root", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("support", type=Path)
    a.add_argument("--record", action="store_true")
    args = a.parse_args()
    configure()
    if args.record:
        args.out.mkdir()
    with installed():
        extract(args.root / NAME, args.support, args.out, args.record)
