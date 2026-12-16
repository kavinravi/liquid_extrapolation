"""Extract deterministic event windows from the verified UCI 322 archive."""

import hashlib
import sys
from itertools import islice
from pathlib import Path
from zipfile import ZipFile

import numpy as np

SHA = "8b6323b801363e11343ba1a5a7718e76666b715e753b3a40dbdfd1838d953fe7"
RECORDS = {
    "co": ("ethylene_CO.txt", 4208261, (210, 75, 64)),
    "methane": ("ethylene_methane.txt", 4178504, (206, 61, 61)),
}
SPLITS = ("train", "validation", "test")


def windows(controls):
    edge = np.r_[
        0, 1 + np.flatnonzero((np.diff(controls, axis=0) != 0).any(1)), len(controls)
    ]
    e = edge[1:-1]
    e = e[(e - edge[:-2] >= 1200) & (edge[2:] - e > 3600)]
    cuts = np.ceil(len(controls) * np.array([0, 0.6, 0.8, 1])).astype(int)
    return [
        e[(e - 1200 >= lo) & (e + 3600 < hi)]
        for lo, hi in zip(cuts[:-1], cuts[1:], strict=True)
    ]


def readings(stream, indices):
    take, lookup = np.unique(indices, return_inverse=True)

    def selected():
        prev = -1
        for i in take:
            yield next(islice(stream, int(i - prev - 1), None))
            prev = i

    y = np.loadtxt(selected(), usecols=range(3, 19), dtype="<f4")
    if y.shape != (len(take), 16) or not np.isfinite(y).all():
        raise ValueError("Bad readings")
    return y[lookup.ravel()].reshape(*indices.shape, 16)


def extract(source, dest):
    with source.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError("Unexpected UCI archive")
    data = {}
    with ZipFile(source) as archive:
        for name, (file, n, counts) in RECORDS.items():
            with archive.open(file) as f:
                d = np.loadtxt(f, skiprows=1, usecols=(0, 1, 2))
            if d.shape != (n, 3) or not np.isfinite(d).all():
                raise ValueError("Invalid timestamp or controls")
            parts = windows(d[:, 1:])
            if tuple(map(len, parts)) != counts:
                raise ValueError("Selection changed")
            e = np.concatenate(parts)
            idx = e[:, None] + np.arange(-1200, 3601, 50)
            time = d[idx, 0]
            if not (np.diff(time, axis=1) > 0).all():
                raise ValueError("Nonpositive step")
            with archive.open(file) as f:
                next(f)
                data[name + "_y"] = readings(f, idx)
            data[name + "_time"] = time
            data[name + "_u"] = d[e[:, None] + np.array([-1200, 0]), 1:]
            data[name + "_index"] = e
            print(name, counts, flush=True)
    with dest.open("xb") as f:
        np.savez(f, **data)
    print(fingerprint(data))


def fingerprint(data):
    h = hashlib.sha256()
    for k, v in sorted(data.items()):
        h.update(str((k, v.shape, v.dtype.str)).encode())
        h.update(np.ascontiguousarray(v))
    return h.hexdigest()


if __name__ == "__main__":
    extract(*map(Path, sys.argv[1:]))
