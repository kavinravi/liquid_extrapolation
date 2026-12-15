"""Export only the labeled training prefixes, preserving multiplicities across both schedules."""

import json
import lzma
from collections import Counter

from harness.storage import audit, open_bank
from research.evaluate import install
from scripts.conformance import BASE, check
from scripts.identify import observed
from src.pilot import ROOT
from study.run import configure, file_hash, write_json


def export():
    configure()
    install()
    root = ROOT / "results/local/sparse_pilot"
    meta, records = audit(root)
    study = json.loads((BASE / "witnesses.json").read_text())
    if meta["identity"] != study["study"]:
        raise ValueError("Wrong study")
    anchors = {}
    counts = None
    for r in records:
        key = r["key"]
        if key not in study["fits"]:
            continue
        witness = study["fits"][key]
        if (
            r["status"] != "ok"
            or r["trial"] != witness["trial"]
            or r["files"]["weights.pt"] != witness["source"]
        ):
            raise ValueError("Wrong fit")
        entry = r["data"]["train"]
        if entry["key"] in anchors:
            continue
        x, y = open_bank(root, {"train": entry})["train"]
        i, word, t, c = observed(x.numpy(), y.numpy())
        actual = Counter(
            (int(j), "".join(map(str, s[:k])), int(v))
            for j, s, k, v in zip(i, word, t, c, strict=True)
        )
        if counts is not None and counts != actual:
            raise ValueError("Schedules used different observations")
        counts = actual
        anchors[entry["key"]] = entry["sha256"]
    if len(anchors) != 2 or sum(counts.values()) != 24576:
        raise ValueError("Missing schedules or observations")
    out = dict(
        study=study["study"], sources=anchors, rows=[[*k, v] for k, v in sorted(counts.items())]
    )
    path = BASE / "observations.json.xz"
    path.write_bytes(lzma.compress(json.dumps(out, separators=(",", ":")).encode()))
    result = check()
    write_json(BASE / "boundary.json", result)
    files = (
        path,
        BASE / "boundary.json",
        ROOT / "scripts/conformance.py",
        ROOT / "scripts/observation_export.py",
    )
    write_json(
        BASE / "observation_hashes.json", {str(p.relative_to(ROOT)): file_hash(p) for p in files}
    )
    print(result)


if __name__ == "__main__":
    export()
