"""Compress each calibrated forecast to the three coefficients of its squared error."""

from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np

from blends import READOUTS, installed
from harness import TASKS
from harness.plan import digest, source_hashes
from harness.storage import read_manifest, read_record, require
from study.run import configure, file_hash, put_data

DEVICES = ("longer", "second")
PARTS = (*DEVICES, *READOUTS)


def gram(a):
    a, b = a[..., 0].reshape(len(a), -1), a[..., 1].reshape(len(a), -1)
    return np.stack([np.mean(z, axis=1) for z in (a * a, a * b, b * b)], axis=-1)


def paired(values):
    return np.stack([values[k].astype(float).reshape(-1, 2, 12) for k in DEVICES], -1)


def signal(y):
    x = paired(y)
    return gram(x), gram((x[:, 0] - x[:, 1]) / 2)


def error(pred, y):
    first, second = (pred[k].astype(float) for k in DEVICES)
    require(
        all(
            first.shape == v.shape == (512, 12, 1) and np.isfinite(v).all()
            for v in pred.values()
        ),
        "Wrong shape",
    )
    for k, (a, b) in READOUTS.items():
        require(
            np.max(abs(pred[k] - (a * first + b * second))) < 0.0005,
            "Readout fails superposition",
        )
    return gram(paired(pred) - paired(y))


def collect(study):
    meta = read_manifest(study)
    cfg = meta["config"]
    require(
        source_hashes(cfg) == meta["sources"]
        and cfg["eval_size"] == 512
        and cfg["case_seed"] is None,
        "Wrong plan",
    )
    methods = [
        m for m, spec in cfg["models"].items() if spec["kwargs"].get("rule") == "ridge"
    ]
    require(
        len(methods) == 10 and all(m.startswith("ridge_") for m in methods),
        "Unrecognized decoder",
    )
    values = []
    trials = {}
    for name in cfg["tasks"]:
        for seed in cfg["seeds"]:
            bank = TASKS[name].batches(seed, 512)
            with TemporaryDirectory(dir=study.parent) as tmp:
                expected = put_data(Path(tmp), bank)
            targets = {k: bank[k][1].numpy() for k in PARTS}
            for m in methods:
                key = f"{name}/{seed}/{m}"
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
                    "Wrong predictions",
                )
                with np.load(p, allow_pickle=False) as f:
                    pred = {k: f[k] for k in PARTS}
                values.append(error(pred, targets))
                trials[key] = r["trial"]
    vector = np.stack(values)
    require(vector.shape == (640, 256, 3), "Incomplete matrix export")
    return vector, dict(
        study=meta["identity"],
        trials=digest(trials),
        models=methods,
        source=file_hash(Path(__file__)),
    )


def run(root, out, record):
    if record:
        out.mkdir()
    for name in ("blend_a", "blend_b"):
        start = time.perf_counter()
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
        print(name, len(a), file_hash(p), time.perf_counter() - start, flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--record", action="store_true")
    a = p.parse_args()
    configure()
    with installed():
        run(a.root, a.out, a.record)
