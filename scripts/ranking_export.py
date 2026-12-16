"""Check the model forecasts against training records, then export exact decisions."""

from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from harness import TASKS
from harness.plan import digest, source_hashes
from harness.storage import read_manifest, read_record, require
from ranking import ARMS, CLOCKS, FOLDS, NAMES, PREFIX, STUDIES, TEST, installed
from scripts.learning_data import ARCHIVE, DATASETS, read
from study.run import configure, file_hash, put_data

METHODS = tuple(
    a + ("_scaled" if scaled else "") for scaled, a in product((False, True), ARMS)
)
SIZES = (10, 2)


def decisions(values, size):
    require(
        size in SIZES and values.shape[-1] % size == 0 and np.isfinite(values).all(),
        "Bad decision panel",
    )
    x = values.reshape(*values.shape[:-1], -1, size)
    return (x == x.max(axis=-1, keepdims=True)).reshape(values.shape)


def compact(values, goal):
    require(
        values.shape[-2:] == goal.shape and np.isfinite(goal).all(), "Wrong outcomes"
    )
    winner = np.stack([np.packbits(decisions(values, s), axis=-1) for s in SIZES])
    mse = np.square(values.astype(float) - goal).mean(-1)
    return dict(winner=winner, mse=mse)


def assemble(study):
    meta = read_manifest(study)
    info = meta["config"]
    seeds = STUDIES[study.name]
    require(
        list(seeds) == info["seeds"]
        and tuple(info["tasks"]) == NAMES
        and tuple(info["models"]) == METHODS
        and source_hashes(info) == meta["sources"],
        "Changed ranking study",
    )
    forecasts = np.full(
        (len(seeds), len(METHODS), len(CLOCKS), DATASETS, len(TEST)), np.nan, dtype="f"
    )
    ids = {}
    for i, seed in enumerate(seeds):
        for k, t in enumerate(NAMES):
            bank = TASKS[t].batches(seed, len(TEST), 65536)
            with TemporaryDirectory() as tmp:
                expected = put_data(Path(tmp), bank)
            held = FOLDS[1 - k]
            for j, model in enumerate(METHODS):
                key = f"{t}/{seed}/{model}"
                trial = study / "trials" / key / "attempt-001"
                data = trial / "predictions.npz"
                r = read_record(trial / "record.json")
                require(
                    r["key"] == key
                    and r["attempt"] == 1
                    and r["status"] == "ok"
                    and r["study"] == meta["identity"]
                    and r["data"] == expected
                    and r["trial"] == digest([r["study"], key, expected])
                    and file_hash(data) == r["files"]["predictions.npz"],
                    "Incorrect model or input",
                )
                ids[key] = [r["trial"], r["files"]["predictions.npz"]]
                with np.load(data, allow_pickle=False) as f:
                    require(set(f) == {"id", *CLOCKS}, "Wrong predictions")
                    for c, clock in enumerate(CLOCKS):
                        a = f[clock]
                        require(
                            a.shape == (len(held) * len(TEST), 4, 1)
                            and a.dtype == np.float32,
                            "Wrong panel",
                        )
                        forecasts[i, j, c, held, :] = a[:, -1, 0].reshape(
                            len(held), len(TEST)
                        )
    require(
        len(ids) == 640 and np.isfinite(forecasts).all(), "Missing or invalid forecasts"
    )
    return forecasts.astype(float) * 10, dict(identity=meta["identity"], trials=ids)


def run(root, archive, out, record):
    configure()
    if record:
        out.mkdir()
    # Verify the identity of every forecast bank before reading the endpoint.
    with installed():
        panels = {n: assemble(root / n) for n in STUDIES}
    print("inputs-checked", flush=True)
    names, data = read(archive, (50,))
    target = data[:, TEST, 0]
    for n, (pred, ledger) in panels.items():
        q = out / (n + ".npz")
        meta = q.with_suffix(".json")
        values = compact(pred, target)
        if record:
            with q.open("xb") as f:
                np.savez(f, **values)
        with np.load(q, allow_pickle=False) as saved:
            require(set(saved) == set(values), "Changed rankings")
            for name, a in values.items():
                np.testing.assert_array_equal(saved[name], a, strict=True)
        details = ledger | dict(
            archive=ARCHIVE,
            source=file_hash(Path(__file__)),
            prefix=PREFIX,
            targets=sha256(target.tobytes()).hexdigest(),
            names=names,
            file=file_hash(q),
        )
        if record:
            with meta.open("x") as f:
                json.dump(details, f, sort_keys=True)
                f.write("\n")
        require(json.loads(meta.read_text()) == details, "Changed data or predictions")
        print(n, len(ledger["trials"]), file_hash(meta), flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    run(args.root, args.archive, args.directory, args.record)
