"""Reduce the two original Zenodo records to samples without fitting any model."""

import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile
from collections import Counter

import numpy as np

HASHES = {
    "35": "befa32cddc535360bd2d1e59a16d5eeca69d83e3d1a59e3c57db0a5b8b777120",
    "20": "6c96d621204caa4779c03995b228e470aba894cb89df668cb6748ba52b119caa",
}
COUNTS = {"35": dict(SIN=99, PWM=117, QDC=12, BIAS=64), "20": dict(SIN=41, PWM=118)}
SAMPLES = 256


def checksum(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def sample(stream):
    # The overview lists H before B. The CSV header, ranges and measured dB/dt put B first.
    if stream.readline().strip() != b"t_s,B_T,H_Aperm,dBdt_Tpers":
        raise ValueError("Unknown ring columns")
    t, b, h, v = np.loadtxt(stream, delimiter=",", dtype=np.float64).T
    if (
        len(t) <= SAMPLES
        or not np.isfinite([t, b, h, v]).all()
        or not np.all(t[1:] > t[:-1])
    ):
        raise ValueError("Non-finite, short or unordered ring trajectory")
    if (
        np.max(np.abs(b)) > 2
        or not np.corrcoef(np.gradient(b, t), v)[0, 1] >= 0.7
        or np.ptp(v) <= 0
    ):
        raise ValueError("Check flux units and derivative")
    period = t[-1] - t[0]
    # Keep original observations, with their actual durations. Drop the duplicate endpoint.
    idx = np.arange(SAMPLES) * (len(t) - 1) // SAMPLES
    time = t[idx] - t[0]
    area = np.sum(0.5 * (h[1:] + h[:-1]) * np.diff(b))
    return np.column_stack((time, b[idx], h[idx])), period, area, len(t)


def extract(directory):
    names, loops, periods, lost, sizes = [], [], [], [], []
    for ring, expected in HASHES.items():
        base = "Ring" + ring + "_Dataset_Txt"
        archive = directory / (base + ".zip")
        if checksum(archive) != expected:
            raise ValueError("Wrong Zenodo archive")
        count = Counter()
        with ZipFile(archive) as z:
            for f in sorted(z.namelist()):
                parts = f.split("/")
                if len(parts) != 3:
                    continue
                root, kind, name = parts
                if (
                    root != base
                    or not name.startswith(kind + "_B")
                    or not name.endswith(".txt")
                ):
                    continue
                count[kind] += 1
                with z.open(f) as src:
                    try:
                        loop, period, energy, size = sample(src)
                    except ValueError as error:
                        raise ValueError(f) from error
                names.append(ring + "/" + name[:-4])
                loops.append(loop)
                periods.append(period)
                lost.append(energy)
                sizes.append(size)
        if count != COUNTS[ring] or len(set(names)) != len(names):
            raise ValueError("Record count mismatch")
        print(ring, dict(count), flush=True)
    return {
        "names": np.array(names),
        "loops": np.array(loops, dtype="<f4"),
        "seconds": np.array(periods),
        "area": np.array(lost),
        "sizes": np.array(sizes, dtype="<i4"),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("directory", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--record", action="store_true")
    args = cli.parse_args()
    data = extract(args.directory)
    if args.record:
        with args.output.open("xb") as stream:
            np.savez(stream, **data)
    with np.load(args.output, allow_pickle=False) as saved:
        if set(saved.files) != set(data):
            raise ValueError("Field mismatch")
        for k, v in data.items():
            np.testing.assert_array_equal(v, saved[k], strict=True)
    print(args.output.name, args.output.stat().st_size, checksum(args.output))
