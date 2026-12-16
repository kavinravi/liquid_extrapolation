"""Verify the repeated Pivot and export the two corrected reference runs."""

import json
from pathlib import Path

import numpy as np
import torch

import surfaces as sf
from harness import TASKS
from harness.plan import source_hashes
from harness.runner import initialize
from harness.storage import audit, open_bank, read_record, require
from scripts import surface_scores as sc
from scripts.compare import write_csv
from scripts.sweep_summary import OUT, index
from src.pilot import ROOT
from study.run import configure, file_hash, write_json


def run():
    configure()
    name = "surface_midpoint"
    parent = "surface_replication"
    root = ROOT / "results/local" / name
    entry = index(OUT / name / "report")
    original = index(OUT / parent / "report")
    require(entry["max_abs"] == 0 and entry["replayed"] == entry["planned"] == 288, "Missing fits")
    scores, params, checks = [], [], []
    with sf.installed():
        meta, records = audit(root)
        cfg = meta["config"]
        require(
            meta["identity"] == entry["id"] and source_hashes(cfg) == meta["sources"],
            "Changed study",
        )
        current = None
        for r in records:
            task, tag, arm = r["key"].split("/")
            seed = int(tag)
            require(r["status"] == "ok" and r["attempt"] == 1, "Expected first fits")
            if seed != current:
                prior = root.parent / parent / "trials" / task / tag / "pivot/attempt-001"
                old = read_record(prior / "record.json")
                require(old["study"] == original["id"] and old["status"] == "ok", "Changed parent")
                bank = open_bank(root, r["data"])
                truth = sc.verify(seed, bank)
                grid = sc.grid(seed)
                shape, rate, power = sf.system(seed)
                current = seed
            require(r["data"] == old["data"], "Different training or test data")
            folder = root / "trials" / r["key"] / "attempt-001"
            if arm == "pivot":
                result = {}
                for k in ("weights.pt", "predictions.npz"):
                    digest = file_hash(prior / k)
                    require(r["files"][k] == old["files"][k] == digest, "Changed repeat")
                    result[k] = digest
                checks.append(dict(seed=seed, original=old["trial"], repeat=r["trial"], **result))
            net = initialize(TASKS[task], cfg["models"][arm], cfg["training"]["width"], seed, "cpu")
            require(net.score.beta == 0.5, "Incorrect reference")
            net.load_state_dict(
                torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
            )
            tags = dict(
                task=task,
                seed=seed,
                model=arm,
                trial=r["trial"],
                attempt=1,
                id_ok=r["id_ok"],
                shape=json.dumps(shape),
                truth_power=power,
                truth_rate=rate,
            )
            weights = {k: v.tolist() for k, v in net.state_dict().items()}
            params.append(
                tags | dict(weights=json.dumps(weights, separators=(",", ":"), allow_nan=False))
            )
            with np.load(folder / "predictions.npz", allow_pickle=False) as pred:
                measurements, _ = sc.obs.measure(None, task, bank, truth, pred, None)
            require(abs(measurements["weak"] - r["primary"]) < 1e-14, "Changed score")
            scores.append(tags | sc.sensor(net, grid) | measurements)
    require(len(scores) == len(params) == 288 and len(checks) == 96, "Missing scores")
    out = OUT / (name + "_scores")
    out.mkdir()
    files = {}
    for stem, data in (("scores", scores), ("parameters", params), ("repeats", checks)):
        path = out / (stem + ".csv")
        write_csv(path, data)
        files[path.name] = file_hash(path)
    sources = (Path(__file__), Path(sc.__file__), Path(sc.obs.__file__))
    write_json(
        out / "manifest.json",
        dict(
            study=entry["id"],
            reference=original["id"],
            sources={str(k.relative_to(ROOT)): file_hash(k) for k in sources},
            files=files,
        ),
    )
    print(len(scores), len(checks))


if __name__ == "__main__":
    run()
