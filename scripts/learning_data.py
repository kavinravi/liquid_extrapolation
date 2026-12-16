"""Read selected validation checkpoints from the original pinned LCBench release."""

from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from harness.storage import require
from study.run import file_hash

ARCHIVE = "e1e286b8908e079b18951f06536cae11757517b2ff294d73d0f5427b2911ffa7"
URL = "https://ndownloader.figshare.com/files/21188598"
DATASETS = 35
RUNS = 2000


def records(stream):
    """Stream one run at a time. Upstream loss logs include nonstandard Infinity."""
    decode = json.JSONDecoder().raw_decode
    buf = ""
    pos = 0

    def take(delimiters):
        nonlocal buf, pos
        while True:
            while pos < len(buf) and buf[pos].isspace():
                pos += 1
            if pos < len(buf):
                if delimiters:
                    require(buf[pos] in delimiters, "Malformed LCBench file")
                    pos += 1
                    return buf[pos - 1]
                try:
                    item, pos = decode(buf, pos)
                    return item
                except json.JSONDecodeError:
                    pass
            part = stream.read(65536)
            require(part and len(buf) - pos < 131072, "Malformed or oversized run")
            buf = buf[pos:] + part.decode("ascii")
            pos = 0

    take("{")
    while True:
        name = take("")
        take(":")
        take("{")
        while True:
            key = take("")
            take(":")
            yield name, int(key), take("")
            if take(",}") == "}":
                break
        if take(",}") == "}":
            break
    require(not buf[pos:].strip() and not stream.read(1), "Trailing data")


def read(path, epochs):
    """Return percentages, stored epoch numbers 1 through 50, ordered by task and run."""
    require(file_hash(Path(path)) == ARCHIVE, "Unexpected LCBench archive")
    require(epochs and set(epochs) <= set(range(1, 51)), "Invalid epochs")
    keys = np.array(epochs)
    history, specs = {}, {}
    with ZipFile(path) as z:
        (item,) = z.infolist()
        require(
            item.filename == "data_2k_lw.json" and item.file_size == 974453809,
            "Unexpected LCBench member",
        )
        with z.open(item) as f:
            for name, i, r in records(f):
                log = r["log"]
                if name not in history:
                    history[name] = np.full((RUNS, len(keys)), np.nan)
                panel = history[name]
                spec = sha256(json.dumps(r["config"], sort_keys=True).encode()).digest()
                require(
                    0 <= i < RUNS
                    and np.isnan(panel[i]).all()
                    and specs.setdefault(i, spec) == spec
                    and r["results"]["budget"] == 50
                    and r["results"]["seed"] == 1
                    and log["epoch"] == list(range(52))
                    and len(log["Train/val_accuracy"]) == 52,
                    "Unexpected run identity or epoch grid",
                )
                scores = np.asarray(log["Train/val_accuracy"], float)[keys]
                require(
                    np.all((scores >= 0) & (scores <= 100)),
                    "Invalid validation accuracy",
                )
                panel[i] = scores
    names = sorted(history)
    data = np.stack([history[k] for k in names])
    require(
        len(set(specs.values())) == RUNS
        and len(names) == DATASETS
        and np.isfinite(data).all(),
        "Incomplete LCBench",
    )
    return names, data


def pairs():
    return np.random.default_rng(967401).permutation(RUNS).reshape(-1, 2)


def gaps(data):
    a, b = pairs().T
    return data[:, a] - data[:, b]


def close(history):
    first, last = history[..., 0], history[..., 1]
    return (first * last > 0) & (np.abs(last) <= 2) & (np.abs(first) > np.abs(last))
