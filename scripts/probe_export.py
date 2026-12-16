"""Extract only short predictions and the two 2.4 forecasts from verified ML2 fits."""

from argparse import ArgumentParser
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from harness import TASKS
from harness.plan import digest, source_hashes
from harness.storage import read_manifest, require
from probes import CHANNELS, installed, summarize, TICKS
from scripts.retro_verify import record
from study.run import configure, file_hash, put_data


def compact(raw):
    require(TICKS[-1] == 2400, "Missing final query")
    return np.vstack((raw["four"][0], raw["one"][-1, 0], raw["eight"][-1, -1]))


def build(path, output, save, selected):
    meta = read_manifest(path)
    cfg = meta["config"]
    require(source_hashes(cfg) == meta["sources"], "Unmatched source")
    steps = cfg["training"]["steps"]
    identities = {}
    rows = {}
    for task, seed in product(cfg["tasks"], cfg["seeds"]):
        keys = [f"{task}/{seed}/{m}" for m in cfg["models"]]
        if selected:
            keys = [k for k in keys if k in selected]
            if not keys:
                continue
        bank = TASKS[task].batches(
            seed,
            cfg["eval_size"],
            steps * cfg["training"]["batch_size"],
            case_seed=cfg["case_seed"],
        )
        with TemporaryDirectory(dir=output) as tmp:
            expected = put_data(Path(tmp), bank)
        targets = {k: y.numpy() for k, (_, y) in bank.items() if k != "train"}
        for key in keys:
            r, trial = record(path, meta["identity"], key)
            p = trial / "predictions.npz"
            require(
                r["updates"] == steps
                and r["data"] == expected
                and file_hash(p) == r["files"][p.name],
                "Mismatched observations or predictions",
            )
            with np.load(p, allow_pickle=False) as f:
                require(set(f) == set(targets), "Wrong query grids")
                raw = {k: f[k] for k in targets}
            require(
                all(
                    a.shape == targets[k].shape
                    and a.dtype == np.float32
                    and np.isfinite(a).all()
                    for k, a in raw.items()
                )
                and summarize(raw, targets) == r["metrics"],
                "Cannot reproduce forecast scores",
            )
            identities[key] = (r["trial"], r["files"][p.name])
            if selected:
                rows[key] = np.stack([raw["one"][:, 0], raw["eight"][:, -1]])
            else:
                rows[key] = compact(raw)
    require(not selected or set(rows) == selected, "Missing requested trajectory")
    data = np.stack(list(rows.values()))
    require(data.shape[-1] == CHANNELS, "Wrong output count")
    dest = output / (path.name + ".npy")
    receipt = dest.with_suffix(".json")
    if save:
        with dest.open("xb") as f:
            np.save(f, data, allow_pickle=False)
    np.testing.assert_array_equal(data, np.load(dest, allow_pickle=False), strict=True)
    info = dict(
        study=meta["identity"],
        file=file_hash(dest),
        source=file_hash(Path(__file__)),
        trials=digest({k: v[0] for k, v in identities.items()}),
        predictions=digest(identities),
        count=len(rows),
        keys=list(rows) if selected else [],
    )
    if save:
        with receipt.open("x") as f:
            json.dump(info, f, sort_keys=True)
            f.write("\n")
    require(json.loads(receipt.read_text()) == info, "Export mismatch")
    print(path.name, len(rows), info["file"], flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--record", action="store_true")
    p.add_argument("--curves", nargs="+")
    a = p.parse_args()
    if a.record:
        a.out.mkdir()
    configure()
    with installed():
        build(a.root / "probe_pilot", a.out, a.record, set(a.curves or []))
