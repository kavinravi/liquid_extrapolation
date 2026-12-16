"""Evaluate command history pairs with the frozen three-stage checkpoints."""

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch

from chains import installed
from harness.plan import source_hashes
from harness.storage import read_manifest, read_record, require
from scripts.compare import write_csv
from scripts.deadlines import TASKS, cases, report
from scripts.history_transfer import checkpoint
from study.run import configure, file_hash

SOURCES = ("deadlines", "deadlines_transfer", "history_probe", "history_transfer")
BLOCKS = {
    f"chain_{b}": tuple(range(s, s + 16)) for b, s in (("a", 96985), ("b", 106189))
}


@torch.inference_mode()
def forecasts(net, x):
    def final(sequence):
        a = torch.from_numpy(sequence)
        result = torch.cat([net(t)[:, -1, 0] for t in a.flatten(0, -3).split(128)])
        return result.reshape(a.shape[:-2]).numpy()

    direct = final(x)
    equal = x[1].copy()
    equal[..., -1, -1] /= 2
    middle = final(equal)
    next_token = equal[..., -1:, :].copy()
    next_token[..., -1, 0] = middle
    twice = final(np.concatenate((equal, next_token), axis=-2))
    return np.concatenate((direct, twice[None])), middle


def run(root, out, record):
    configure()
    meta = read_manifest(root)
    cfg = meta["config"]
    require(
        tuple(cfg["seeds"]) == BLOCKS[root.name]
        and source_hashes(cfg) == meta["sources"]
        and set(TASKS) <= set(cfg["tasks"])
        and len(cfg["models"]) == 8
        and cfg["training"]["width"] == 48,
        "Wrong source study",
    )
    if record:
        out.mkdir()
        (out / "raw").mkdir()
    rows = []
    runs = []
    with installed():
        for task in TASKS:
            for s in cfg["seeds"]:
                start = time.perf_counter()
                pairs = [cases(task.split("_")[-1], s, k) for k in (0, 1)]
                arrays = {
                    f"{t}_{k}": v for t, a in enumerate(pairs) for k, v in a.items()
                }
                for model in cfg["models"]:
                    info, net = checkpoint(root, meta, task, s, model)
                    path = root / f"trials/{task}/{s}/{model}/attempt-001/record.json"
                    info["bank"] = read_record(path)["data"]["train"]["key"]
                    for t, a in enumerate(pairs):
                        p, q = forecasts(net, a["x"])
                        arrays[f"{model}_{t}"] = p
                        arrays[f"{model}_{t}_half"] = q
                        rows.extend(
                            info | dict(tail=t) | r for r in report(a["truth"], p)
                        )
                raw = out / "raw" / f"{task}_{s}.npz"
                if record:
                    with raw.open("xb") as f:
                        np.savez(f, **arrays)
                else:
                    with np.load(raw, allow_pickle=False) as data:
                        require(set(arrays) == set(data), "Incomplete raw record")
                        for k, v in arrays.items():
                            np.testing.assert_array_equal(v, data[k], strict=True)
                runs.append(
                    dict(
                        raw=raw.name,
                        sha256=file_hash(raw),
                        seconds=time.perf_counter() - start,
                    )
                )
                print(task, s, len(rows), flush=True)
    require(len(rows) == 2304 and len(runs) == 48, "Missing scores")
    table = out / "scores.csv"
    receipt = out / "receipt.json"
    if record:
        write_csv(table, rows)
    with table.open() as f:
        require(
            list(csv.DictReader(f))
            == [{k: str(v) for k, v in r.items()} for r in rows],
            "Changed forecasts",
        )
    data = dict(
        study=meta["identity"],
        scores=file_hash(table),
        runs=runs,
        torch=str(torch.__version__),
        numpy=np.__version__,
        sources={
            n + ".py": file_hash(Path(__file__).with_name(n + ".py")) for n in SOURCES
        },
    )
    if record:
        with receipt.open("x") as f:
            json.dump(data, f, indent=2)
            f.write("\n")
    old = json.loads(receipt.read_text())
    for item, prev in zip(runs, old["runs"], strict=True):
        require(prev["seconds"] > 0, "Invalid timing")
        item["seconds"] = prev["seconds"]
    require(data == old, "Changed receipt")
    print(root.name, len(rows), file_hash(table), file_hash(receipt), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    run(args.root, args.output, args.record)
