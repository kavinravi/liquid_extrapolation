"""Repeat the five failed pilot probes with an explicit sum at fixed weights."""

import json

import numpy as np
import torch

from conditional import Basis
from harness import TASKS
from harness.runner import initialize
from harness.storage import open_bank, read_manifest, read_record, require
from scripts.compare import write_csv
from scripts.settings_replay import recognized
from scripts.sweep_summary import OUT, index
from settings import installed
from src.pilot import ROOT
from study.run import configure, file_hash, write_json


@torch.inference_mode()
def repeat(net, bank):
    old = net.attention.net
    new = Basis(old.kind, old.rule)
    new.load_state_dict(old.state_dict())
    net.attention.net = new
    try:
        for k, (x, _) in bank.items():
            x = x[:4]
            yield k, net(x).numpy(), net(x.flip(0)).flip(0).numpy()
    finally:
        net.attention.net = old


def run():
    configure()
    base = OUT / "settings_pilot"
    replay = base / "replay.json"
    raw = ROOT / "results/local/settings_pilot"
    saved = ROOT / "results/local/settings_reduction/raw"
    dest = OUT / "settings_reduction"
    study = index(base / "report")
    meta = read_manifest(raw)
    cfg = meta["config"]
    require(meta["identity"] == study["id"] and study["failed"] == 5, "Different pilot")
    saved.mkdir(parents=True)
    rows, files = [], {}
    for event in json.loads(replay.read_text())["order_failures"]:
        name = event["key"]
        task, seed, arm = name.split("/")
        require(recognized(arm, event["error"]), "Different failure")
        folder = raw / "trials" / name / "attempt-001"
        for item, sha in (
            (folder / "record.json", event["record"]),
            (folder / "weights.pt", event["weights"]),
            (raw / event["saved"], event["sha256"]),
        ):
            require(file_hash(item) == sha, "Changed pilot")
        record = read_record(folder / "record.json")
        net = initialize(
            TASKS[task], cfg["models"][arm], cfg["training"]["width"], int(seed), "cpu"
        )
        net.load_state_dict(
            torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
        )
        bank = open_bank(raw, {k: v for k, v in record["data"].items() if k != "train"})
        data = {}
        with np.load(raw / event["saved"], allow_pickle=False) as old:
            for split, base_out, flip in repeat(net.eval(), bank):

                def diff(bits):
                    k = f"{split}_{bits}"
                    return abs(old[k + "_base"] - old[k + "_flip"]).max()

                data[split + "_base"], data[split + "_flip"] = base_out, flip
                rows.append(
                    dict(
                        key=name,
                        split=split,
                        matmul32=diff(32),
                        matmul64=diff(64),
                        sum32=abs(base_out - flip).max(),
                        change=abs(base_out - old[split + "_32_base"]).max(),
                    )
                )
        target = saved / (record["trial"] + ".npz")
        with target.open("xb") as f:
            np.savez_compressed(f, **data)
        files["raw/" + target.name] = file_hash(target)
    require(len(files) == 5 and len(rows) == 53, "Changed row count")
    dest.mkdir()
    write_csv(dest / "scores.csv", rows)
    files["scores.csv"] = file_hash(dest / "scores.csv")
    write_json(
        dest / "manifest.json",
        dict(
            study=study["id"],
            replay=file_hash(replay),
            source=file_hash(ROOT / "scripts/settings_reduction.py"),
            sources={"conditional/__init__.py": file_hash(ROOT / "conditional/__init__.py")},
            files=files,
        ),
    )
    print(
        len(rows), {k: max(r[k] for r in rows) for k in ("matmul32", "matmul64", "sum32", "change")}
    )


if __name__ == "__main__":
    with installed():
        run()
