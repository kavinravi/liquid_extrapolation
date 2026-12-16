"""Check identical fits under hidden reversals and score predictions against the paired mean."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

import readouts as r
from harness.storage import open_bank, require
from scripts import orbit_scores
from scripts.endpoint_study import Archive
from scripts.readout_replication import NAME, PARENT, SEEDS
from scripts.readout_study import ITERATED, LOCAL, PILOT
from scripts.sweep_summary import OUT, index
from src.pilot import ROOT
from study.run import configure, file_hash

SECTIONS = {
    key: [name for name in r.LAWS if name.startswith(key)]
    for key in ("slow", "linear", "cross", "ripple", "full", "weak", "blind")
}
SPLITS = r.SPLITS[1:]


def label(method, step):
    final = 3 if method in ITERATED else 0
    require(method in PILOT and 0 <= step <= final, "Unexpected method")
    return method if step == final else f"{method}_{step}"


def decompose(truth, pred, blind):
    require(
        truth.shape == pred.shape
        and truth.ndim == 2
        and len(truth) in (1, 2)
        and np.isfinite(pred).all(),
        "Misaligned observations",
    )
    if blind:
        require(len(pred) == 2 and np.array_equal(pred[0], pred[1]), "Identical fits diverged")
        mean = truth.mean(axis=0, keepdims=True)
    else:
        mean = truth
    mse = np.mean((truth - pred) ** 2)
    floor = np.mean((truth - mean) ** 2)
    excess = np.mean((pred - mean) ** 2)
    np.testing.assert_allclose(mse, floor + excess, rtol=5e-13, atol=2e-29)
    return mse, floor, excess


def check_blind(trials, seed, model):
    (u, pa), (v, pb) = [trials["readouts_blind" + suffix, seed, model] for suffix in ("p", "m")]
    require(
        u["data"]["train"] == v["data"]["train"] and u["data"]["id"] == v["data"]["id"],
        "Blind labels differ",
    )
    same = u["files"]["weights.pt"] == v["files"]["weights.pt"]
    if not same:
        x, y = [
            torch.load(p / "weights.pt", weights_only=True, map_location="cpu") for p in (pa, pb)
        ]
        torch.testing.assert_close(x, y, rtol=0, atol=0)
    return dict(
        seed=seed,
        model=model,
        plus=u["files"]["weights.pt"],
        minus=v["files"]["weights.pt"],
        byte_equal=same,
        prediction_plus=u["files"]["predictions.npz"],
        prediction_minus=v["files"]["predictions.npz"],
    )


def results(root, cfg, trials, seed, source):
    archive = json.loads((source / "manifest.json").read_text())
    require(
        archive["seed"] == seed
        and archive["files"]["scores.csv"] == file_hash(source / "scores.csv"),
        "Missing recovery scores",
    )
    truth, predictions, scores = {}, {}, {}
    for task in cfg["tasks"]:
        records = [trials[task, seed, m] for m in cfg["models"]]
        ids = records[0][0]["data"]
        require(
            all(rec["data"] == ids and rec["study"] == archive["study"] for rec, _ in records)
            and {k: v["key"] for k, v in ids.items()} == archive["keys"][task],
            "Changed training bank",
        )
        bank = open_bank(root, ids)
        truth[task] = {k: bank[k][1][:, -1, 0].numpy().astype(float) for k in SPLITS}
        for model, (rec, path) in zip(cfg["models"], records, strict=True):
            with np.load(path / "predictions.npz") as f:
                predictions[task, model] = {k: f[k][:, -1, 0].astype(float) for k in SPLITS}
            scores[task, model] = (rec["id_ok"], rec["attempt"] == 1, rec["primary"])
    with (source / "scores.csv").open() as f:
        for row in csv.DictReader(f):
            task, method, i = row["task"], row["method"], int(row["step"])
            key = task, label(method, i)
            name = f"raw/{task}_{method}_{i}.npz"
            path = LOCAL / source.relative_to(OUT) / name
            require(
                key not in scores
                and int(row["seed"]) == seed
                and row["train_key"] == archive["keys"][task]["train"]
                and file_hash(path) == archive["files"][name],
                "Wrong calibration record",
            )
            with np.load(path) as data:
                predictions[key] = {k: data[k] for k in SPLITS}
            scores[key] = (row["id_ok"] == "True", True, float(row["switch"]))
            for k in SPLITS:
                rmse = np.sqrt(np.mean((truth[task][k] - predictions[key][k]) ** 2))
                require(rmse == float(row[k]), "Wrong scalar score")
    require(len(scores) == len(cfg["tasks"]) * (len(cfg["models"]) + 25), "Missing model")
    return truth, predictions, scores


def run(pilot, replay):
    configure()
    parent = "readout_pilot" if pilot else PARENT
    folder = OUT / parent
    info = index(folder / "report")
    with r.installed():
        cfg, trials = orbit_scores.verified(LOCAL / parent, info)
    seeds = (50991,) if pilot else SEEDS
    require(tuple(cfg["seeds"]) == seeds and len(cfg["models"]) == 20, "Different settings")
    arch = Archive(parent + "_checks", replay)
    sources = [
        Path(__file__),
        Path(orbit_scores.__file__),
        Path(r.__file__),
        folder / "plan.json",
        folder / "report/study.json",
        ROOT / "scripts/readout_study.py",
        ROOT / "scripts/readout_replication.py",
    ]
    checks, rows = [], []
    for seed in seeds:
        source = OUT / "readout_identification" if pilot else OUT / NAME / str(seed)
        sources.append(source / "manifest.json")
        truth, pred, scores = results(LOCAL / parent, cfg, trials, seed, source)
        checks.extend(check_blind(trials, seed, m) for m in cfg["models"])
        for panel, laws in SECTIONS.items():
            tasks = ["readouts_" + key for key in laws]
            target = {k: np.stack([truth[t][k] for t in tasks]) for k in SPLITS}
            for model in sorted({m for _, m in scores}):
                qualified, first, primary = zip(*(scores[t, model] for t in tasks), strict=True)
                row = dict(
                    seed=seed,
                    panel=panel,
                    model=model,
                    worlds=len(laws),
                    passes=sum(qualified),
                    id_ok=all(qualified),
                    first=all(first),
                )
                for k, y in target.items():
                    p = np.stack([pred[t, model][k] for t in tasks])
                    mse, floor, excess = decompose(y, p, panel == "blind")
                    row[k] = np.sqrt(mse)
                    row["zero_" + k] = np.sqrt(np.mean(y**2))
                    row["floor_" + k] = np.sqrt(floor)
                    row["excess_" + k] = np.sqrt(excess)
                    if k == "id":
                        np.testing.assert_array_equal(
                            np.mean((y - p) ** 2, axis=1) < 0.25 * np.mean(y**2, axis=1), qualified
                        )
                    if k == "switch":
                        np.testing.assert_allclose(
                            np.sqrt(np.mean((y - p) ** 2, axis=1)), primary, atol=0, rtol=5e-15
                        )
                rows.append(row)
        print(seed, len(rows), flush=True)
    require(len(rows) == 315 * len(seeds), "Missing panel")
    arch.finish(
        dict(scores=rows, checks=checks),
        sources,
        study=info["id"],
        replay=file_hash(folder / "replay.json"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--replay", action="store_true")
    run(**vars(parser.parse_args()))
