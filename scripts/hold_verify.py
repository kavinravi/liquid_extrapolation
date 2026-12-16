"""Pair every clock variant with the actual trained network it uses on ML2."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from harness.plan import checkpoint, digest, load_config
from harness.storage import read_manifest, require
from longhold import SOURCES
from retrofits import installed
from scripts.retro_verify import BASE, STABLE, record
from study.run import file_hash

RAW = (BASE, *("ridge_" + m for m in SOURCES))


def parent(model, spec):
    if model in RAW:
        return model
    if model == "end":
        require(
            spec["factory"] == "retrofits:Graft" and spec["kwargs"] == {"mode": "end"},
            "Changed End",
        )
        return BASE
    args = spec["kwargs"]
    require(
        spec["factory"] == "longhold:Reclock"
        and args["source"] in SOURCES
        and model == args["source"] + "_" + args["method"],
        "Unrecognized clock edit",
    )
    return "ridge_" + args["source"]


def verify(cfg, folder):
    name = Path(cfg["models"][BASE]["checkpoint"]).parts[2]
    require(name in ("blend_a", "blend_b"), "Unknown original study")
    root = Path("../sweeps") / name
    old = read_manifest(root)
    originals = {}
    inputs = {}
    for task, seed in product(cfg["tasks"], cfg["seeds"]):
        for model, spec in cfg["models"].items():
            src = parent(model, spec)
            key = f"{task}/{seed}/{src}"
            if src == model:
                rec, d = record(root, old["identity"], key)
                require(
                    rec["updates"] == 2048
                    and spec
                    == old["config"]["models"][src]
                    | {"checkpoint": spec["checkpoint"]},
                    "Invalid source",
                )
                originals[key] = rec["trial"], rec["files"]["weights.pt"]
            elif src != BASE:
                require(
                    spec["kwargs"]["spec"] == cfg["models"][src]["kwargs"]["spec"],
                    "Wrong encoder",
                )
            path = root / "trials" / key / "attempt-001/weights.pt"
            require(checkpoint(spec, task, seed) == path, "Wrong checkpoint assignment")
            inputs[f"{task}/{seed}/{model}"] = originals[key][1]
    result = dict(
        source=old["identity"],
        originals=len(originals),
        digest=digest(originals),
        checker=file_hash(Path(__file__)),
        inputs=digest(inputs),
    )
    if folder is None:
        return result
    meta = read_manifest(folder)
    require(meta["config"] == cfg and meta["checkpoints"] == inputs, "Wrong run")
    trials = {}
    maxima = dict.fromkeys(STABLE, 0.0)
    count = 0
    for task, seed in product(cfg["tasks"], cfg["seeds"]):
        raw = {}
        data = None
        for model, spec in cfg["models"].items():
            key = f"{task}/{seed}/{model}"
            rec, d = record(folder, meta["identity"], key)
            if data is None:
                data = rec["data"]
            f = d / "predictions.npz"
            require(
                rec["updates"] == rec["tokens"] == rec["labels"] == 0
                and rec["input_checkpoint"] == inputs[key]
                and rec["data"] == data
                and file_hash(f) == rec["files"][f.name],
                "Unexpected fit, input or prediction",
            )
            trials[key] = rec["trial"]
            src = parent(model, spec)
            with np.load(f, allow_pickle=False) as bank:
                if src == model:
                    raw[model] = {g: bank[g] for g in STABLE}
                    continue
                for g, v in raw[src].items():
                    pred = bank[g]
                    require(
                        v.shape == pred.shape
                        and np.isfinite(v).all()
                        and np.isfinite(pred).all(),
                        "Invalid prediction",
                    )
                    maxima[g] = max(maxima[g], float(np.abs(pred - v).max()))
                    count += pred.size
    require(max(maxima.values()) < 1e-4, "Short commands changed")
    return dict(
        **result,
        identity=meta["identity"],
        trials=digest(trials),
        checked=count,
        maxima=maxima,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("study")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    with installed():
        cfg = load_config("configs/" + args.study + ".json")
        print(
            json.dumps(
                verify(cfg, Path("../sweeps") / args.study if args.verify else None)
            )
        )
