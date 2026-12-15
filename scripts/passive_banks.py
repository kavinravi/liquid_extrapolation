"""Rebuild the exact interval-study inputs on CPU to share them across estimators."""

import json
from exposure import installed
from harness import TASKS
from src.pilot import ROOT
from study.run import configure, put_data, write_json


def run():
    configure()
    meta = json.loads((ROOT / "configs/exposure_replication.json").read_text())
    fit = meta["training"]
    size = fit["batch_size"] * fit["steps"]
    root = ROOT / "results/local/passive_inputs"
    root.mkdir()
    with installed():
        for task in meta["tasks"]:
            for seed in meta["seeds"]:
                batches = TASKS[task].batches(
                    seed, meta["eval_size"], size, case_seed=meta["case_seed"]
                )
                data = put_data(root, batches)
                write_json(root / f"{task}-{seed}.json", data)
                print(task, seed, data["train"]["key"], flush=True)
    if len(list((root / "data").glob("*.npz"))) != len(meta["tasks"]) * (len(meta["seeds"]) + 8):
        raise ValueError("Expected shared evaluation banks and unique training sets")


if __name__ == "__main__":
    run()
