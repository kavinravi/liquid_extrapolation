"""Evaluate replayed Transformers and training-bank filters on state-preserving paths."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from chains import installed
from harness.plan import source_hashes
from harness.storage import open_bank, read_manifest, read_record, require
from scripts.deadlines import TASKS, report
from scripts.deadlines_transfer import BLOCKS, forecasts, SOURCES as PREVIOUS
from scripts.deadlines_controls import controls
from scripts.detour import PATHS, histories
from scripts.history_transfer import checkpoint
from scripts.pause_transfer import MODELS, raw_record, write
from scripts.response_filters import ARMS, fit
from study.run import configure, file_hash

SOURCES = (
    *PREVIOUS,
    "pause_transfer",
    "response_filters",
    "deadlines_controls",
    "detour",
    "detour_transfer",
)


def trial(root, meta, task, seed):
    paths = dict(histories(task.split("_")[-1], seed))
    arrays = {tag + "_" + k: v for tag, p in paths.items() for k, v in p.items()}
    rows = []
    data = read_record(root / f"trials/{task}/{seed}/swiglu/attempt-001/record.json")[
        "data"
    ]["train"]
    a, b = open_bank(root, {"train": data})["train"]
    require(len(a) == 24576, "Wrong training set")
    arrays["coef"] = fit(a.numpy(), b.numpy())
    refs = {tag: controls(arrays["coef"], p) for tag, p in paths.items()}
    for model in MODELS + ARMS:
        if model in ARMS:
            info = dict(
                task=task, seed=seed, model=model, trial="", weights="", passed=1
            )
        else:
            info, net = checkpoint(root, meta, task, seed, model)
            r = read_record(
                root / f"trials/{task}/{seed}/{model}/attempt-001/record.json"
            )
            require(r["data"]["train"] == data, "Training data differ")
        for tag, p in paths.items():
            key = model + "_" + tag
            if model in ARMS:
                pred = refs[tag][..., ARMS.index(model)]
            else:
                pred, arrays[key + "_half"] = forecasts(net, p["x"])
            arrays[key] = pred
            ref = "large" if tag.startswith("large") else "small"
            base = arrays[model + "_" + ref]
            for i, s in enumerate(report(p["truth"], pred)):
                delta = np.diff(pred[i], axis=-1)
                original = np.diff(base[i], axis=-1)
                truth = np.diff(p["truth"][min(i, 1)], axis=-1)
                q = dict(
                    path=tag,
                    bank=data["key"],
                    flip=(np.sign(delta) != np.sign(original)).mean(),
                    movement=np.sqrt(
                        np.mean((delta - original) ** 2) / np.mean(truth**2)
                    ),
                )
                rows.append(info | q | s)
    require(len(rows) == len(PATHS) * 30, "Incomplete trial")
    return rows, arrays


def run(root, out, record):
    configure()
    meta = read_manifest(root)
    cfg = meta["config"]
    require(
        tuple(cfg["seeds"]) == BLOCKS[root.name]
        and source_hashes(cfg) == meta["sources"]
        and set(TASKS) <= set(cfg["tasks"])
        and set(cfg["models"]) == set(MODELS)
        and cfg["training"]["width"] == 48,
        "Changed source study",
    )
    if record:
        out.mkdir()
        (out / "raw").mkdir()
    runs, rows = [], []
    with installed():
        for task in TASKS:
            for s in cfg["seeds"]:
                start = time.perf_counter()
                scores, arrays = trial(root, meta, task, s)
                rows.extend(scores)
                file = out / "raw" / f"{task}_{s}.npz"
                raw_record(file, arrays, record)
                runs.append(
                    dict(
                        raw=file.name,
                        sha256=file_hash(file),
                        seconds=time.perf_counter() - start,
                    )
                )
                print(task, s, len(rows), flush=True)
    file = out / "scores.csv"
    write(file, rows, record)
    receipt = out / "receipt.json"
    data = dict(
        study=meta["identity"],
        scores=file_hash(file),
        runs=runs,
        torch=str(torch.__version__),
        numpy=np.__version__,
        sources={
            k + ".py": file_hash(Path(__file__).with_name(k + ".py")) for k in SOURCES
        },
    )
    if record:
        with receipt.open("x") as f:
            json.dump(data, f, indent=2)
            f.write("\n")
    old = json.loads(receipt.read_text())
    for r, p in zip(runs, old["runs"], strict=True):
        require(0 < p["seconds"] < float("inf"), "Invalid time")
        r["seconds"] = p["seconds"]
    require(data == old, "Replay differs")
    print(root.name, len(rows), file_hash(file), file_hash(receipt), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    run(args.root, args.output, args.record)
