"""Recreate every fit bank and retain the per-waveform errors and return forecasts."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from flux import NAMES, installed, summary
from flux.data import ordinary, read
from harness import TASKS
from harness.plan import digest, source_hashes
from harness.storage import read_manifest, read_record, require
from study.run import configure, file_hash, put_data

LOOPS = ("loop", "loop_linear", "loop_measured", "loop_short")


def compact(raw, labels):
    result = {k: raw[k][:, -1, 0] for k in LOOPS}
    for split in ("coarse", "loop"):
        y = labels[split].astype(float)
        err = raw[split] - y
        result[split + "_mse"] = np.mean(err**2, axis=(1, 2))
        change = raw[split + "_linear"][:, 3::4].astype(float) - raw[split]
        result[split + "_drift"] = np.array(
            [np.max(abs(change)), np.sqrt(np.mean(change**2))]
        )
    return result


def build(path, output, record):
    meta = read_manifest(path)
    cfg = meta["config"]
    require(source_hashes(cfg) == meta["sources"], "Unmatched profile")
    identities = {}
    payload = {}
    schedules = {}
    for task in cfg["tasks"]:
        band, material = NAMES[task]
        rows = {}
        for seed in cfg["seeds"]:
            n = cfg["training"]["steps"] * cfg["training"]["batch_size"]
            bank = TASKS[task].batches(seed, cfg["eval_size"], n)
            with TemporaryDirectory(dir=output) as tmp:
                expected = put_data(Path(tmp), bank)
            plan = ordinary(read(material), band, seed=seed, size=n)
            schedules[f"{task}/{seed}"] = {
                k: sha256(v.tobytes()).hexdigest() for k, v in vars(plan).items()
            }
            labels = {k: y.numpy() for k, (_, y) in bank.items() if k != "train"}
            for m in cfg["models"]:
                key = f"{task}/{seed}/{m}"
                trial = path / "trials" / key / "attempt-001"
                r = read_record(trial / "record.json")
                p = trial / "predictions.npz"
                require(
                    r["study"] == meta["identity"]
                    and r["key"] == key
                    and r["status"] == "ok"
                    and r["attempt"] == 1
                    and r["data"] == expected
                    and r["trial"] == digest([r["study"], key, expected])
                    and r["files"]["predictions.npz"] == file_hash(p),
                    "Wrong fit, inputs or predictions",
                )
                identities[key] = (r["trial"], r["files"]["predictions.npz"])
                with np.load(p, allow_pickle=False) as f:
                    require(set(f) == set(labels), "Incorrect forecast bank")
                    raw = {k: f[k] for k in labels}
                require(
                    all(
                        v.dtype == np.float32
                        and v.shape == labels[k].shape
                        and np.isfinite(v).all()
                        for k, v in raw.items()
                    ),
                    "Wrong forecast shape",
                )
                require(
                    summary(raw, labels) == r["metrics"],
                    "Cannot reproduce forecast scores",
                )
                for k, v in compact(raw, labels).items():
                    rows.setdefault(k, []).append(v)
        for k, a in rows.items():
            payload[task + "_" + k] = np.stack(a).reshape(
                len(cfg["seeds"]), len(cfg["models"]), -1
            )
    target = output / (path.name + ".npz")
    receipt = target.with_suffix(".json")
    if record:
        with target.open("xb") as stream:
            np.savez(stream, **payload)
    with np.load(target, allow_pickle=False) as saved:
        require(tuple(saved) == tuple(payload), "Missing decisions")
        for k, v in payload.items():
            np.testing.assert_array_equal(v, saved[k], strict=True)
    info = dict(
        study=meta["identity"],
        file=file_hash(target),
        source=file_hash(Path(__file__)),
        trials=digest({k: v[0] for k, v in identities.items()}),
        predictions=digest(identities),
        schedules=schedules,
        count=len(identities),
    )
    if record:
        with receipt.open("x") as f:
            json.dump(info, f, sort_keys=True)
            f.write("\n")
    require(json.loads(receipt.read_text()) == info, "Export mismatch")
    print(path.name, len(identities), info["file"], flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("names", nargs="+")
    p.add_argument("--record", action="store_true")
    a = p.parse_args()
    if a.record:
        a.out.mkdir()
    configure()
    with installed():
        for name in a.names:
            require(
                name.startswith("flux_") and name.replace("_", "").isalnum(),
                "Unknown forecast study",
            )
            build(a.root / name, a.out, a.record)
