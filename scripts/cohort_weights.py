"""Bind each frozen cohort forecaster to the trial that trained it."""

import json
from pathlib import Path

from cohorts import MODELS, TASK, installed
from harness.plan import checkpoint, digest, load_config
from harness.storage import read_manifest, read_record, require
from study.run import file_hash


def source(root, meta, key):
    attempt = root / "trials" / key / "attempt-001"
    path = attempt / "weights.pt"
    r = read_record(attempt / "record.json")
    sha = file_hash(path)
    require(
        r["study"] == meta["identity"]
        and r["trial"] == digest([r["study"], key, r["data"]])
        and r["key"] == key
        and r["status"] == "ok"
        and r["attempt"] == 1
        and r["files"]["weights.pt"] == sha
        and r["updates"] == meta["config"]["training"]["steps"],
        "Source trial mismatch",
    )
    return r["trial"], sha


def original(model):
    kind, arm = model.split("_", 1)
    return "share_" + kind, arm


def records(root, cfg):
    meta = read_manifest(root)
    old = meta["config"]
    require(
        cfg["tasks"] == [TASK]
        and tuple(cfg["models"]) == MODELS
        and cfg["seeds"] == old["seeds"]
        and cfg["training"] == old["training"],
        "Unmatched roster",
    )
    entries = {}
    for m, spec in cfg["models"].items():
        t, arm = original(m)
        require(
            spec["factory"] == "cohorts:Frozen"
            and t in old["tasks"]
            and spec["kwargs"]
            == old["models"][arm]["kwargs"] | {"folded": t == "share_folded"},
            "Changed architecture",
        )
        for s in cfg["seeds"]:
            key = f"{t}/{s}/{arm}"
            require(
                checkpoint(spec, TASK, s)
                == root / f"trials/{key}/attempt-001/weights.pt",
                "Changed checkpoint path",
            )
            entries[key] = source(root, meta, key)
    return dict(study=meta["identity"], count=len(entries), sha256=digest(entries))


if __name__ == "__main__":
    with installed():
        print(
            json.dumps(
                dict(
                    source=file_hash(Path(__file__)),
                    **{
                        k: records(
                            Path("../sweeps/share_" + k),
                            load_config("configs/cohort_" + k + ".json"),
                        )
                        for k in "ab"
                    },
                )
            )
        )
