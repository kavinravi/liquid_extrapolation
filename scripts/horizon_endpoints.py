"""Collect the already replayed forecasts of both fixed alternatives at both deadlines."""

import json
from pathlib import Path
import sys

import numpy as np

from harness.storage import require
from scripts.pause_transfer import BLOCKS, MODELS, TASKS
from study.run import file_hash

VIEWS = ("0_measured", "8_measured", "8_split")


def extract(src):
    seeds = BLOCKS["schedule_confirm_" + src.name[-1]]
    receipt = src / "receipt.json"
    meta = json.loads(receipt.read_text())
    require(
        src.name in ("pause_a", "pause_b")
        and file_hash(src / "scores.csv") == meta["scores"],
        "Invalid source",
    )
    hashes = {r["raw"]: r["sha256"] for r in meta["runs"]}
    require(len(hashes) == len(meta["runs"]) == 64, "Missing raw files")
    result = np.empty((4, 16, 3, 8, 2, 128, 2), dtype=np.float64)
    for i, t in enumerate(TASKS):
        for j, s in enumerate(seeds):
            path = src / "raw" / f"{t}_{s}.npz"
            require(file_hash(path) == hashes[path.name], "Changed Pause raw record")
            with np.load(path, allow_pickle=False) as d:
                for k, v in enumerate(VIEWS):
                    for idx, m in enumerate(MODELS):
                        p = d[m + "_" + v]
                        require(
                            p.shape == (2, 128, 2, 2) and p.dtype == np.float64,
                            "Unexpected forecast",
                        )
                        result[i, j, k, idx] = p[:, :, 1]
    require(np.isfinite(result).all(), "Bad forecast")
    return dict(
        study=meta["study"],
        receipt=file_hash(receipt),
        source=file_hash(Path(__file__)),
        seeds=np.array(seeds),
        models=np.array(MODELS),
        tasks=np.array(TASKS),
        views=np.array(VIEWS),
        prediction=result,
    )


def main():
    src, path = map(Path, sys.argv[1:])
    data = extract(src)
    if not path.exists():
        with path.open("xb") as f:
            np.savez(f, **data)
    else:
        with np.load(path, allow_pickle=False) as saved:
            require(set(saved) == set(data), "Changed fields")
            for k, v in data.items():
                np.testing.assert_array_equal(saved[k], np.asarray(v), strict=True)
    print(path.name, data["study"], data["receipt"], file_hash(path), flush=True)


if __name__ == "__main__":
    main()
