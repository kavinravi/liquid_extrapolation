"""Raise the state cap on the five unresolved CfC grids, retaining the original search results."""

import json
import time

import numpy as np
import torch

from scripts.certcheck import check_network
from scripts.certify import make_step, search
from scripts.closures import arrays, digest
from extension.composition import model, SIZES
from src.pilot import ROOT
from study.run import configure, write_json


@torch.inference_mode()
def run(base):
    weights = base / "private/cfccheckpoints.npz"
    out = base / "private/extended"
    out.mkdir(exist_ok=False)
    summary = json.loads((base / "certificates.json").read_text())
    results = []
    with np.load(weights, allow_pickle=False) as archive:
        for r in summary["results"]:
            if r["status"] != "limit" or r["arm"] != "point_cfc":
                continue
            t = time.monotonic()
            task, seed = r["task"], r["seed"]
            raw = arrays(archive, f"{task}_{seed}")
            net = model("point_cfc", dict(task=task, width=64))
            net.load_state_dict({k: torch.from_numpy(v) for k, v in raw.items()})
            net.eval()
            n = SIZES[task]
            stats, graph = search(make_step(net, n), 64, n, r["m"], limit=131072)
            if stats["status"] == "closed":
                check_network(
                    graph, {k: v.astype(np.float64) for k, v in raw.items()}, "point_cfc", n, r["m"]
                )
            file = out / r["file"]
            np.savez_compressed(file, **graph)
            record = dict(
                task=task,
                seed=seed,
                m=r["m"],
                file=file.name,
                source=r["source"],
                sha256=digest(file),
                elapsed=time.monotonic() - t,
                **stats,
            )
            print(record, flush=True)
            results.append(record)
    assert len(results) == 5
    write_json(
        base / "extended.json",
        dict(
            limit=131072,
            weights=digest(weights),
            parent=digest(base / "certificates.json"),
            results=results,
        ),
    )


if __name__ == "__main__":
    configure()
    run(ROOT / "results/study")
