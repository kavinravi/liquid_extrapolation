"""Extract the forecast endpoints required for the decision on ML2."""

from argparse import ArgumentParser
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from harness import TASKS
from harness.plan import digest, source_hashes
from harness.storage import read_manifest, require
from scripts.retro_verify import record
from study.run import configure, file_hash, put_data
from switchpaths import installed, summarize, N

NAME = "modes_pilot"
ENDPOINTS = 2 + 2 * (N + 1) ** 2


def extract(path, out, save):
    meta = read_manifest(path)
    cfg = meta["config"]
    require(source_hashes(cfg) == meta["sources"], "Unmatched experiment")
    steps = cfg["training"]["steps"]
    trials = {}
    predictions = {}
    panels = []
    for task, seed in product(cfg["tasks"], cfg["seeds"]):
        bank = TASKS[task].batches(
            seed,
            cfg["eval_size"],
            steps * cfg["training"]["batch_size"],
            case_seed=cfg["case_seed"],
        )
        with TemporaryDirectory(dir=out) as d:
            data = put_data(Path(d), bank)
        targets = {k: y.numpy() for k, (_, y) in bank.items() if k != "train"}
        for m in cfg["models"]:
            key = f"{task}/{seed}/{m}"
            r, folder = record(path, meta["identity"], key)
            p = folder / "predictions.npz"
            require(
                r["data"] == data
                and r["updates"] == steps
                and r["files"][p.name] == file_hash(p),
                "Unmatched data or predictions",
            )
            with np.load(p, allow_pickle=False) as f:
                require(set(f) == set(targets), "Unexpected query bank")
                raw = {k: f[k] for k in targets}
            require(
                all(
                    v.shape == targets[k].shape
                    and v.dtype == np.float32
                    and np.isfinite(v).all()
                    for k, v in raw.items()
                )
                and summarize(raw, targets) == r["metrics"],
                "Scores disagree",
            )
            trials[key] = r["trial"]
            predictions[key] = r["files"][p.name]
            panels.append(
                np.concatenate([raw[k][:, -1] for k in ("probe", "fine", "coarse")])
            )
    x = np.stack(panels)
    require(x.shape == (len(trials), ENDPOINTS, 2), "Unexpected panel")
    file = out / (NAME + ".npy")
    if save:
        with file.open("xb") as f:
            np.save(f, x, allow_pickle=False)
    np.testing.assert_array_equal(np.load(file, allow_pickle=False), x, strict=True)
    info = dict(
        study=meta["identity"],
        count=len(x),
        file=file_hash(file),
        source=file_hash(Path(__file__)),
        predictions=digest(predictions),
        trials=digest(trials),
    )
    receipt = file.with_suffix(".json")
    if save:
        with receipt.open("x") as f:
            json.dump(info, f, sort_keys=True)
            f.write("\n")
    require(json.loads(receipt.read_text()) == info, "Inconsistent export")
    print(NAME, len(x), info["file"], flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    if args.record:
        args.out.mkdir()
    configure()
    with installed():
        extract(args.root / NAME, args.out, args.record)
