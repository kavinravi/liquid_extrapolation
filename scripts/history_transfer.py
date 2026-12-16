"""Probe replayed scheduling checkpoints on matched histories with CUDA disabled."""

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch

from harness import TASKS as registry
from harness.plan import digest, source_hashes
from harness.runner import initialize
from harness.storage import read_manifest, read_record, require
from scheduling import installed
from scripts import history_probe as probe
from scripts.compare import write_csv
from study.run import configure, file_hash

SOURCES = ("history_probe", "history_transfer")
BLOCKS = {
    f"schedule_confirm_{k}": tuple(range(start, start + 16))
    for k, start in (("a", 71327), ("b", 71343))
}


def checkpoint(root, meta, task, seed, model):
    key = f"{task}/{seed}/{model}"
    trial = root / "trials" / key / "attempt-001"
    r = read_record(trial / "record.json")
    path = trial / "weights.pt"
    require(
        r["key"] == key
        and r["attempt"] == 1
        and r["status"] == "ok"
        and r["trial"] == digest([meta["identity"], key, r["data"]])
        and r["study"] == meta["identity"]
        and file_hash(path) == r["files"]["weights.pt"],
        "Invalid source trial",
    )
    net = initialize(registry[task], meta["config"]["models"][model], 48, seed, "cpu")
    net.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True), strict=True
    )
    info = dict(
        task=task,
        seed=seed,
        model=model,
        trial=r["trial"],
        weights=r["files"]["weights.pt"],
        passed=int(r["id_ok"]),
    )
    return info, net.eval().double()


def simulate(net, pair):
    p, mixed = probe.forecasts(net, pair["x"])
    rows = [
        dict(
            grid=g,
            **probe.measure(
                pair["truth"][j],
                pair["weights"],
                pair["x"][j, :, 0, 0, -1, 0],
                p[j],
                mixed[j],
            ),
        )
        for j, g in enumerate(probe.GRIDS)
    ]
    return rows, p, mixed


def run(root, out, record):
    configure()
    meta = read_manifest(root)
    cfg = meta["config"]
    require(
        tuple(cfg["seeds"]) == BLOCKS[root.name]
        and cfg["training"]["width"] == 48
        and set(probe.TASKS) <= set(cfg["tasks"])
        and len(cfg["models"]) == 18
        and source_hashes(cfg) == meta["sources"],
        "Wrong schedule study",
    )
    if record:
        out.mkdir()
        (out / "raw").mkdir()
    rows, ledger = [], []
    with installed():
        for task in probe.TASKS:
            for seed in cfg["seeds"]:
                start = time.perf_counter()
                cases = [probe.pairs(task.split("_")[1], seed, t) for t in range(2)]
                arrays = {
                    f"{k}_{t}": v for t, c in enumerate(cases) for k, v in c.items()
                }
                for model in cfg["models"]:
                    info, net = checkpoint(root, meta, task, seed, model)
                    for tail, case in enumerate(cases):
                        summary, pred, swapped = simulate(net, case)
                        if model == "swiglu":
                            np.testing.assert_array_equal(pred, swapped)
                        arrays[f"{model}_{tail}"] = pred
                        arrays[f"swapped_{model}_{tail}"] = swapped
                        rows.extend(info | dict(tail=tail) | r for r in summary)
                raw = out / "raw" / f"{task}_{seed}.npz"
                if record:
                    with raw.open("xb") as f:
                        np.savez(f, **arrays)
                else:
                    with np.load(raw, allow_pickle=False) as saved:
                        require(set(saved) == set(arrays), "Missing probe array")
                        for k, v in arrays.items():
                            np.testing.assert_array_equal(saved[k], v, strict=True)
                ledger.append(
                    dict(
                        raw=raw.name,
                        sha256=file_hash(raw),
                        seconds=time.perf_counter() - start,
                    )
                )
                print(task, seed, len(rows), flush=True)
    require(len(rows) == 4608 and len(ledger) == 64, "Incomplete probes")
    table = out / "scores.csv"
    receipt = out / "receipt.json"
    if record:
        write_csv(table, rows)
    with table.open() as f:
        require(
            list(csv.DictReader(f))
            == [{k: str(v) for k, v in r.items()} for r in rows],
            "Different scores",
        )
    result = dict(
        study=meta["identity"],
        scores=file_hash(table),
        runs=ledger,
        torch=str(torch.__version__),
        numpy=np.__version__,
        sources={
            name + ".py": file_hash(Path(__file__).with_name(name + ".py"))
            for name in SOURCES
        },
    )
    if record:
        with receipt.open("x") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
    previous = json.loads(receipt.read_text())
    for r, old in zip(ledger, previous["runs"], strict=True):
        require(old["seconds"] > 0, "Missing elapsed time")
        r["seconds"] = old["seconds"]
    require(previous == result, "Changed probe receipt")
    print(root.name, len(rows), file_hash(table), file_hash(receipt), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    run(args.root, args.output, args.record)
