"""Build error second moments for a single instrument combining 24 recorded signals."""

import json
import os
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from differentials import GRIDS, META, installed, layout, rapid, records
from harness import TASKS
from harness.plan import digest, source_hashes
from harness.storage import read_manifest, read_record, require
from study.run import configure, file_hash, put_data

N = 24
TASK = "gap_transfer"


def moment(x, index, devices=N):
    """Average over schedules and endpoints after integrating independent records."""
    require(
        x.ndim == 2 and index.shape == (len(x),) and np.isfinite(x).all(),
        "Bad observations",
    )
    counts = np.bincount(index)
    require(len(counts) % devices == 0 and counts.min() > 0, "Missing device")

    def average(y):
        return np.stack([np.bincount(index, z) / counts for z in y.T], -1)

    mu = average(x)
    var = average((x - mu[index]) ** 2)
    means = mu.reshape(-1, devices, x.shape[1]).transpose(0, 2, 1).reshape(-1, devices)
    return means.T @ means / len(means) + np.diag(
        var.reshape(-1, devices, x.shape[1]).mean((0, 2))
    )


def grouping(key, x):
    _, owner, a, b = layout(key, False)
    if key == "rapid":
        code, windows = rapid(os.environ["RAPID_FILE"])[1], 1
    else:
        code, windows = records()[1][key][1], 4
    _, code = np.unique(code, return_inverse=True)
    schedule = code.repeat(windows) * windows + np.arange(len(x)) % windows
    index = schedule * N + owner
    require(
        np.bincount(index).min() >= 4
        and len(np.unique(schedule)) == (2 if key == "rapid" else 16),
        "Incomplete schedules",
    )
    q = x.numpy().copy()
    q[:, 0, 2:META:4] = 0
    _, first = np.unique(schedule, return_index=True)
    require(np.array_equal(q, q[first[schedule]]), "Mixed commands")
    return index, a, b


def gram(pred, signed, y, group):
    idx, a, b = group
    require(
        pred.shape == y.shape == (len(idx), 4, 1)
        and signed.shape == (2 * len(idx), 4, 1),
        "Wrong output shape",
    )
    p = pred.astype(float) * 100
    residual = (
        signed.astype(float).reshape(-1, 2, 4, 1) * 100
        - (p[a] - p[b])[:, None] * np.array([1.0, -1.0])[None, :, None, None]
    )
    require(np.sqrt(np.mean(residual**2)) < 0.01, "Inconsistent linear measurements")
    return moment((p - 100 * y.astype(float))[..., 0], idx)


def collect(study):
    meta = read_manifest(study)
    cfg = meta["config"]
    require(
        source_hashes(cfg) == meta["sources"]
        and cfg["tasks"] == [TASK]
        and cfg["eval_size"] == 20760
        and cfg["case_seed"] is None,
        "Wrong plan",
    )
    models = [m for m in cfg["models"] if m.startswith(("project_", "ridge_"))]
    require(
        len(models) == 18
        and all(
            cfg["models"][m]["factory"] == "differentials.models:Trace"
            and cfg["models"][m]["kwargs"]["rule"] == m.split("_", 1)[0]
            for m in models
        ),
        "Wrong measurement map",
    )
    bank = TASKS[TASK].batches(0, 20760)
    with TemporaryDirectory(dir=study.parent) as tmp:
        expected = put_data(Path(tmp), bank)
    groups = {k: grouping(k, bank[k][0]) for k in GRIDS}
    trials = {}
    values = []
    for seed in cfg["seeds"]:
        for m in models:
            key = f"{TASK}/{seed}/{m}"
            folder = study / "trials" / key / "attempt-001"
            r = read_record(folder / "record.json")
            p = folder / "predictions.npz"
            require(
                r["key"] == key
                and r["status"] == "ok"
                and r["attempt"] == 1
                and r["study"] == meta["identity"]
                and r["trial"] == digest([r["study"], key, r["data"]])
                and {k: v for k, v in r["data"].items() if k != "train"} == expected
                and file_hash(p) == r["files"]["predictions.npz"],
                "Wrong forecasts",
            )
            with np.load(p, allow_pickle=False) as f:
                values.append(
                    [
                        gram(f[k], f["gap_" + k], bank[k][1].numpy(), groups[k])
                        for k in GRIDS
                    ]
                )
            trials[key] = r["trial"]
    x = np.stack(values)
    require(x.shape == (216, 3, N, N) and len(trials) == 216, "Incomplete cohort")
    return x, dict(
        study=meta["identity"],
        trials=digest(trials),
        models=models,
        source=file_hash(Path(__file__)),
    )


def run(root, out, record):
    if record:
        out.mkdir()
    for name in ("gap_a", "gap_b"):
        a, meta = collect(root / name)
        target = out / (name + ".npy")
        p = target.with_suffix(".json")
        if record:
            with target.open("xb") as f:
                np.save(f, a, allow_pickle=False)
        np.testing.assert_array_equal(
            np.load(target, allow_pickle=False), a, strict=True
        )
        meta["file"] = file_hash(target)
        if record:
            with p.open("x") as f:
                json.dump(meta, f, indent=2)
                f.write("\n")
        require(json.loads(p.read_text()) == meta, "Receipt mismatch")
        print(name, len(a), file_hash(p), flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--record", action="store_true")
    configure()
    with installed():
        run(**vars(p.parse_args()))
