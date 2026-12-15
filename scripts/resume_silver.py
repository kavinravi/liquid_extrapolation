"""Finish only the missing predictions of the interrupted locked Silverbox evaluation."""

import json
from pathlib import Path

import numpy as np
import torch

from harness import build_model
from scripts.alias_scores import load_study
from scripts.compare import write_csv
from scripts.silver_transfer import (
    DROP,
    GRID,
    METHODS,
    OFFICIAL,
    SHA,
    Y_SCALE,
    encode,
    installed,
    predict,
    scores,
    stitch,
)
from src.pilot import ROOT
from study.run import configure, file_hash, utc, write_json


def verify(root, hashes):
    for key, digest in hashes.items():
        p = (root / key).resolve()
        if not p.is_relative_to(root.resolve()) or file_hash(p) != digest:
            raise ValueError(f"Changed evidence {key}")


@torch.inference_mode()
def run():
    configure()
    root, meta, records = load_study("silver_replication")
    cfg = meta["config"]
    out = root.parent / "silver_official"
    public = ROOT / "results/sweeps/silver_official"
    if (out / "manifest.json").exists():
        raise FileExistsError("Evaluation already finished")
    evidence = public / "interruption.json"
    snapshot = json.loads(evidence.read_text())
    verify(public, {"worker.log": snapshot["log_sha256"]})
    verify(out, snapshot["files"])
    info = json.loads((out / "started.json").read_text())
    verify(ROOT, info["sources"])
    if (
        info["study"] != meta["identity"]
        or info["official"] is not True
        or tuple(info["grid"]) != GRID
        or info["archive"] != SHA
    ):
        raise ValueError("Incorrect Silverbox protocol")

    raw = out / "raw"
    with np.load(raw / "measurements.npz") as saved:
        signals = {k: torch.from_numpy(saved[k]) for k in OFFICIAL}
    inputs = {name: encode(s)[0] for name, s in signals.items()}
    calls = [(m, "fixed", "deterministic", True) for m in METHODS]
    for key, r in records.items():
        task, seed, name = key.split("/")
        calls.append((name, seed, r["trial"], r["id_ok"]))
    labels = [f"{m}-{s}.npz" for m, s, _, _ in calls]
    if (
        len(set(labels)) != 160
        or any(f"raw/{key}" not in snapshot["files"] for key in labels[:123])
        or len(snapshot["files"]) != 126
    ):
        raise ValueError("Unexpected interrupted trial inventory")
    for key, filename in zip(records, labels[len(METHODS) :], strict=True):
        dest = raw / filename
        if dest.exists():
            continue
        task, seed, name = key.split("/")
        net = build_model(task, cfg["models"][name], cfg["training"]["width"]).eval()
        weights = root / "trials" / key / "attempt-001/weights.pt"
        net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        arrays = {
            f"{record}_{length}": predict(net, x, length)
            for record, x in inputs.items()
            for length in GRID
        }
        tmp = dest.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f, **arrays)
        tmp.replace(dest)
        print(utc(), name, seed, file_hash(dest), flush=True)

    verify(out, snapshot["files"])
    if {p.name for p in raw.glob("*.npz")} != {*labels, "measurements.npz", "references.npz"}:
        raise ValueError("Unexpected measurement inventory")
    rows = []
    for (model, seed, trial, ok), filename in zip(calls, labels, strict=True):
        with np.load(raw / filename) as arrays:
            if len(arrays.files) != len(GRID) * len(inputs):
                raise ValueError("Incomplete prediction file")
            for record, x in inputs.items():
                truth = signals[record][DROP:, 1].double().numpy()
                for length in GRID:
                    z = stitch(arrays[f"{record}_{length}"], len(x), length) * Y_SCALE
                    for stat in scores(z, truth, record):
                        rows.append(
                            dict(
                                model=model, seed=seed, trial=trial, id_ok=ok, length=length, **stat
                            )
                        )
    write_csv(out / "scores.csv", rows)
    files = {
        str(p.relative_to(out)): file_hash(p)
        for p in [out / "scores.csv", out / "started.json", *raw.glob("*.npz")]
    }
    info["sources"]["scripts/resume_silver.py"] = file_hash(Path(__file__))
    write_json(
        out / "manifest.json",
        dict(**info, end=utc(), files=files, interruption=file_hash(evidence), recovered=123),
    )


if __name__ == "__main__":
    with installed():
        run()
