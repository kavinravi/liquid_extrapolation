"""Compare every stored pilot output to the seeded matrix-logarithm rerun."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from harness.storage import require
from scripts.endpoint_study import Archive
from scripts.readout_study import LOCAL
from scripts.switch_acquisition import PILOT
from scripts.switch_acquisition_replication import NAME, PILOT_SEED
from study.run import file_hash


def compare(replay):
    book = Archive("switch_acquisition_precision", replay)
    roots = [Path(name) / str(PILOT_SEED) for name in (PILOT, NAME)]
    public = [book.out.parent / r for r in roots]
    manifests = [p / "manifest.json" for p in public]
    data = [json.loads(p.read_text()) for p in manifests]
    require(data[0]["files"].keys() == data[1]["files"].keys(), "Missing data")
    changes = []

    def record(name, key, x, y):
        require(x.shape == y.shape and x.dtype == y.dtype, "Different schema")
        loc = x != y
        if np.any(loc):
            size = np.abs(x.astype(float) - y.astype(float))
            changes.append(
                dict(
                    file=name,
                    field=key,
                    count=int(loc.sum()),
                    maximum=size.max(),
                    position=int(np.argmax(size)),
                )
            )

    keys = Counter()
    for name in data[0]["files"]:
        paths = [
            (LOCAL / r if name.startswith("raw/") else p) / name
            for p, r in zip(public, roots, strict=True)
        ]
        for p, m in zip(paths, data, strict=True):
            require(file_hash(p) == m["files"][name], "Digest mismatch")
        if name.startswith("raw/"):
            with np.load(paths[0]) as a, np.load(paths[1]) as b:
                require(a.files == b.files, "Different keys")
                for key in a.files:
                    x, y = a[key], b[key]
                    record(name, key, x, y)
                    keys["raw_values"] += x.size
                    keys["arrays"] += 1
        else:

            def table(p):
                with p.open() as f:
                    return list(csv.DictReader(f))

            a, b = map(table, paths)
            require(len(a) == len(b) and list(a[0]) == list(b[0]), "Changed table")
            for key in a[0]:
                if key.endswith("_s"):
                    continue
                x, y = ([r[key] for r in t] for t in (a, b))
                keys["table_values"] += len(x)
                if x != y:
                    record(name, key, np.array(x, float), np.array(y, float))
    require(bool(changes), "Original discrepancy was not observed")
    book.finish({"changes": changes}, [Path(__file__), *manifests], **dict(keys))
    print(
        keys, len(changes), max(v["maximum"] for v in changes), Counter(v["field"] for v in changes)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    compare(parser.parse_args().replay)
