"""Verify the shared training banks and recover each attention matrix and final accuracy."""

import json

import numpy as np
import torch

from harness.storage import audit, require
from keyed import LOOKUP, SIZE, installed
from routing import sparsemax
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import configure, file_hash, write_json


def run():
    configure()
    scores, banks, parents, sources = [], {}, {}, {}
    for name in ("keyed_pilot", "routing_pilot"):
        raw = ROOT / "results/local" / name
        meta, records = audit(raw)
        parents[name] = meta["identity"]
        replay = OUT / name / "replay.json"
        sources[str(replay.relative_to(ROOT))] = file_hash(replay)
        evidence = json.loads(replay.read_text())
        require(all(r["status"] == "ok" and not r["previous"] for r in records), "Incomplete fit")
        require(
            {r["key"] for r in evidence["records"] if r["max_abs"] == 0}
            == {r["key"] for r in records},
            "Incomplete exact replay",
        )
        for r in records:
            task, seed, arm = r["key"].split("/")
            require(banks.setdefault((task, seed), r["data"]) == r["data"], "Different data")
            if name == "keyed_pilot" and arm not in (
                "single_energy",
                "rational_energy",
                "flex",
                "warp",
            ):
                continue
            folder = raw / "trials" / r["key"] / "attempt-001"
            state = torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
            z = state["score"]
            projected = arm.startswith("projected_")
            p = sparsemax(8 * z) if projected else (32 * z).softmax(-1)
            np.testing.assert_allclose(p.numpy().sum(1), 1, rtol=0, atol=3e-7)
            target = torch.eye(SIZE)[LOOKUP]
            scores.append(
                dict(
                    law=task.split("_")[1],
                    model=arm,
                    projected=projected,
                    id_ok=r["id_ok"],
                    change=r["primary"],
                    correct=int((p.argmax(-1) == torch.as_tensor(LOOKUP)).sum()),
                    exact=int((p == target).all(1).sum()),
                    leak=float((p * (1 - target)).sum(1).mean()),
                    p=json.dumps(p.tolist()),
                )
            )
    require(len(banks) == 5 and len(scores) == 50, "Wrong pilot coverage")
    dest = OUT / "routing_scores"
    dest.mkdir()
    write_csv(dest / "scores.csv", scores)
    sources["scripts/routing_scores.py"] = file_hash(ROOT / "scripts/routing_scores.py")
    write_json(
        dest / "manifest.json",
        dict(
            studies=parents, sources=sources, files={"scores.csv": file_hash(dest / "scores.csv")}
        ),
    )
    print("exact in", sum(s["exact"] == 4 for s in scores), "of", len(scores), "models")


if __name__ == "__main__":
    with installed():
        run()
