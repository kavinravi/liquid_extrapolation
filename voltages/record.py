"""Read four pulse files from an exact, checksum-pinned Zenodo byte range."""

import csv
import hashlib
import io
import os
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np

SHA = "d8ede84654777fd3e72c98f97b644ae62f47f44f2a20dba0a15df203a245456e"
# Offsets of raw DEFLATE streams within the slice, verified against the ZIP directory.
FILES = (
    (120, 998435, "f2b587f57fd4979b4cc36a0e00e7b8b03231d42545df50fa7acf380c8dddc97e"),
    (
        998692,
        983146,
        "7a45df38dab429529a262a7d8068665bd6759347838b546159da8d84791e8ec2",
    ),
    (
        1981974,
        919531,
        "65f10002775eafb3f45c758895ed4ed4c41b29e82e151338579aaa987e271d32",
    ),
    (
        2901642,
        912785,
        "cd7e3d27fdb12e877a5f3744764ca3ac9ad11d392182c3aaaa1aa3df9e4ea6a9",
    ),
)
COUNTS = ((2483, 583, 1285), (2549, 597, 1310), (2379, 558, 1240), (2454, 576, 1272))


def split(cells):
    groups = [[], [], []]
    for kind, a, b, n in (
        ("A", 8, 11, 16),
        ("B", 4, 5, 8),
        ("C", 11, 14, 21),
        ("D", 16, 21, 30),
    ):
        ordered = sorted(
            (c for c in cells if c[0] == kind),
            key=lambda c: hashlib.sha256(("pulse-01/" + c).encode()).digest(),
        )
        if len(ordered) != n:
            raise ValueError("Changed source population")
        for g, chunk in zip(
            groups, (ordered[:a], ordered[a:b], ordered[b:]), strict=True
        ):
            g.extend(sorted(chunk))
    if sorted(sum(groups, [])) != sorted(set(cells)):
        raise ValueError("Broken group assignment")
    return groups


def decode(data):
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError("Wrong pulse archive slice")
    for start, length, sha in FILES:
        raw = zlib.decompress(data[start : start + length], -15)
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError("Wrong pulse CSV")
        reader = csv.reader(io.StringIO(raw.decode()))
        header = next(reader)
        labels = [
            f"{name}_{t}.0s" for name in ("voltage", "current") for t in range(121)
        ]
        if header != [
            "",
            "soc",
            "temperature",
            "direction",
            *labels,
            "measurement_id",
            "cell_id",
        ]:
            raise ValueError("Changed column labels")
        # Only the structural fields and current are used to choose windows.
        ids, signs, v, u = zip(
            *((r[-1], r[3], r[4:125], r[125:-2]) for r in reader), strict=True
        )
        yield (
            np.asarray(ids),
            np.asarray(signs),
            np.asarray(v, float),
            np.asarray(u, float),
        )


def templates(current, codes, train):
    selected = current[train]
    peak = np.abs(selected).max(1, keepdims=True)
    if (peak <= 0).any():
        raise ValueError("Missing command")
    levels = selected / peak
    u = np.stack([np.median(levels[codes[train] == i], 0) for i in range(2)])
    u[:, 0] = 0  # The t=0 sample precedes this sequence.
    return np.rint(2 * u) / 2


@lru_cache(maxsize=1)
def load(path):
    tables = list(decode(Path(path).read_bytes()))
    groups = split(set(tables[0][0]))
    parts = [[] for _ in range(3)]
    commands = []
    for j, (ids, signs, v, u) in enumerate(tables):
        if (
            set(ids) != set(tables[0][0])
            or set(signs) != {"charge", "discharge"}
            or not (np.isfinite(v).all() and np.isfinite(u).all())
        ):
            raise ValueError("Changed cells or readings")
        code = (signs == "discharge").astype(int)
        commands.extend(templates(u, code, np.isin(ids, groups[0])))
        for g, cells in enumerate(groups):
            idx = np.flatnonzero(np.isin(ids, cells))
            if len(idx) != COUNTS[j][g]:
                raise ValueError("Broken split")
            if j < 2 or g == 2:
                owner = [cells.index(c) for c in ids[idx]]
                parts[g].append((np.asarray(owner), 2 * j + code[idx], v[idx]))
    return np.stack(commands), {
        key: tuple(np.concatenate(xs) for xs in zip(*members, strict=True))
        for key, members in zip(
            ("train", "id", "ordinary", "novel"),
            [parts[0], parts[1], parts[2][:2], parts[2][2:]],
            strict=True,
        )
    }


def records():
    return load(os.environ["PULSE_FILE"])
