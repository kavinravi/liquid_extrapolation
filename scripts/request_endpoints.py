"""Read only the six final scalar outcomes from each replayed command-order study."""

from pathlib import Path
import sys

import numpy as np

from harness.plan import digest
from harness.storage import open_bank, read_manifest, read_record, require
from plants import DESIGNS
from study.run import file_hash

MODELS = (
    "swiglu",
    "gru",
    "power",
    "affine",
    "liquid",
    "liquid_const",
    "low_rank",
    "two_stage_both",
)
GRIDS = ("id", "longer")
TASKS = tuple("schedule_" + design for design in DESIGNS)


def extract(src):
    meta = read_manifest(src)
    cfg = meta["config"]
    start = {"schedule_confirm_a": 71327, "schedule_confirm_b": 71343}[src.name]
    seeds = range(start, start + 16)
    require(
        list(seeds) == cfg["seeds"]
        and tuple(cfg["tasks"]) == TASKS
        and set(MODELS) <= set(cfg["models"])
        and cfg["eval_size"] == 128,
        "Wrong cohort",
    )
    pred = np.empty((10, 16, 8, 2, 128, 6), dtype=np.float32)
    truth = np.empty((10, 16, 2, 128, 6), dtype=np.float32)
    ids = []
    for i, t in enumerate(TASKS):
        for j, s in enumerate(seeds):
            data = None
            for k, m in enumerate(MODELS):
                key = f"{t}/{s}/{m}"
                d = src / "trials" / key / "attempt-001"
                r = read_record(d / "record.json")
                path = d / "predictions.npz"
                require(
                    r["status"] == "ok"
                    and r["key"] == key
                    and r["study"] == meta["identity"]
                    and r["trial"] == digest([r["study"], key, r["data"]])
                    and r["files"][path.name] == file_hash(path),
                    "Unexpected predictions",
                )
                ids.append(r["trial"])
                if data is None:
                    data = r["data"]
                    bank = open_bank(
                        src, {f"choose_{g}": data[f"choose_{g}"] for g in GRIDS}
                    )
                    for q, g in enumerate(GRIDS):
                        truth[i, j, q] = (
                            bank[f"choose_{g}"][1][:, -1, 0].numpy().reshape(128, 6)
                        )
                require(r["data"] == data, "Changed evaluation bank")
                with np.load(path, allow_pickle=False) as f:
                    for q, g in enumerate(GRIDS):
                        a = f[f"choose_{g}_path"]
                        require(
                            a.dtype == np.float32 and a.shape[:2] == (768, 11),
                            "Invalid endpoints",
                        )
                        pred[i, j, k, q] = a[:, -1, 0].reshape(128, 6)
    require(np.isfinite(pred).all() and np.isfinite(truth).all(), "Nonfinite endpoint")
    return dict(
        study=meta["identity"],
        trials=digest(sorted(ids)),
        source=file_hash(Path(__file__)),
        seeds=np.array(seeds),
        prediction=pred,
        actual=truth,
    )


def main():
    src, path = map(Path, sys.argv[1:])
    data = extract(src)
    if not path.exists():
        with path.open("xb") as stream:
            np.savez(stream, **data)
    else:
        with np.load(path, allow_pickle=False) as original:
            require(set(data) == set(original), "Changed endpoint fields")
            for k, v in data.items():
                np.testing.assert_array_equal(original[k], np.asarray(v), strict=True)
    print(path.name, data["study"], data["trials"], file_hash(path), flush=True)


if __name__ == "__main__":
    main()
