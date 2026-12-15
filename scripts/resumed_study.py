"""Audit completed sweeps with a recorded external termination during one trial."""

from harness.plan import load_config, source_hashes
from harness.storage import audit
from src.pilot import ROOT


def interrupted(records):
    if any(r["status"] != "ok" for r in records):
        raise ValueError("Unfinished study")
    if any(a["status"] != "interrupted" for r in records for a in r["previous"]):
        raise ValueError("Cannot substitute a retry after a failed trial")
    return [
        dict(key=r["key"], attempt=a["attempt"], files=a["files"])
        for r in records
        for a in r["previous"]
    ]


def load_resumed(study):
    root = ROOT / "results/local" / study
    meta, records = audit(root)
    cfg = meta["config"]
    if (
        cfg != load_config(ROOT / "configs" / (study + ".json"))
        or source_hashes(cfg) != meta["sources"]
    ):
        raise ValueError("Study configuration or sources changed")
    previous = interrupted(records)
    return root, meta, {r["key"]: r for r in records}, previous
