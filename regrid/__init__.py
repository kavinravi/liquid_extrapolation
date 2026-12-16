"""Move observations inside constant holds on otherwise identical voltage forecasts."""

import csv
import hashlib
import io
import os
import zlib
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from contexts import COUNT, META
from extension import paths
from harness import TASKS
from src.tasks import DIMS
from study.models import CLOCK
from voltages import Pulse, examples, records, scores, training
from voltages.record import split, templates

# Units of 0.1 s from the first reading. Remove one sample and insert another.
GRIDS = {"uniform": np.arange(12) * 10}
for drop, i in (("early", 10), ("late", 100)):
    for add, j in (("early", 25), ("late", 85)):
        GRIDS[drop + "_" + add] = np.sort(
            np.r_[np.delete(GRIDS["uniform"], i // 10), j]
        )


def starts(command):
    """Use every 4 s boundary with a transition both in and after the history."""
    if command.shape != (121,) or np.diff(command[1:].reshape(30, 4), axis=1).any():
        raise ValueError("Unexpected pulse slots")
    return np.array(
        [
            t
            for t in range(12, 105, 4)
            if np.ptp(command[t - 11 : t + 1]) and np.ptp(command[t : t + 17])
        ]
    )


@lru_cache(maxsize=1)
def static(path):
    src = Path(path).read_bytes()
    if (
        hashlib.sha256(src).hexdigest()
        != "86eae872e0f41dc03b5662670f8b7b36208783489210edf92cba32aa0d866555"
    ):
        raise ValueError("Wrong Static PsRP 1 slice")
    raw = zlib.decompress(src[117:-16], -15)
    if (
        hashlib.sha256(raw).hexdigest()
        != "1e8ff9907612ca03372dccceb30b447d19dc248e4a92a7bb535eae7e935ee532"
    ):
        raise ValueError("Wrong Static PsRP 1 table")
    reader = csv.reader(io.StringIO(raw.decode()))
    header = [f"{k}_{i / 10:.1f}s" for k in ("voltage", "current") for i in range(1201)]
    if next(reader) != [
        "",
        "soc",
        "temperature",
        "direction",
        *header,
        "measurement_id",
        "cell_id",
    ]:
        raise ValueError("Invalid static columns")
    ids, code, v, u = [], [], [], []
    for r in reader:
        if len(r) != 2408 or r[3] not in ("charge", "discharge"):
            raise ValueError("Invalid static pulse")
        ids.append(r[-1])
        code.append(int(r[3] == "discharge"))
        u.append(np.asarray(r[1205:-2], float))
        v.append(np.asarray(r[4:1205], float))
    cells = set(ids)
    if (
        len(ids) != 4367
        or hashlib.sha256("\n".join(sorted(cells)).encode()).hexdigest()
        != "b91d6729c11383b71bca6c6eb0b240eb04412693ad74f5b1310fa209b2ed671d"
    ):
        raise ValueError("Wrong source population")
    train, _, test = split(cells)
    u, v = np.stack(u), np.stack(v)
    if not (np.isfinite(u).all() and np.isfinite(v).all()):
        raise ValueError("Incomplete static traces")
    nominal = templates(u, np.array(code), np.isin(ids, train))
    # Ignore transient subsecond currents. Use the same nominal one-second
    # holds even on a refined grid, with a check at both new sample times.
    unit = nominal[0, ::10]
    chosen = starts(unit)
    if len(chosen) != 14 or not (nominal[:, ::10] == unit).all():
        raise ValueError("Changed command sequence")
    rows = np.flatnonzero(np.isin(ids, test))
    pos = 10 * (chosen[:, None] - 11) + np.array([25, 85])
    if len(rows) != 1293 or not (nominal[:, pos] == unit[(pos + 9) // 10]).all():
        raise ValueError("Changed static cases")
    return np.array([test.index(ids[i]) for i in rows]), v[rows], unit, chosen


def windows(v, u, cuts, limit=None):
    n = len(v) * len(cuts)
    if limit not in (None, 4, n):
        raise ValueError("Incomplete static bank")
    r = np.arange(n)[:limit]
    row = (r // len(cuts))[:, None]
    t = cuts[r % len(cuts), None]
    last = v[row, 10 * t]
    end = t + 4 * np.arange(1, 5)
    y = torch.from_numpy((10 * (v[row, 10 * end] - last)).astype("f")[..., None])
    bank = {}
    for key, grid in GRIDS.items():
        at = 10 * (t - 11) + grid
        x = np.zeros((len(r), 4, META + 3), dtype="f")
        h = x[:, 0, :META].reshape(-1, COUNT, 4)
        h[..., 0] = u[(at + 9) // 10]
        h[..., 1] = last - 3.5
        h[..., 2] = 10 * (v[row, at] - last)
        h[..., 3] = np.diff(grid, prepend=-10) / 80
        x[..., META] = u[end]
        x[..., META + 1] = last - 3.5
        x[..., META + 2] = 0.5
        bank[key] = (torch.from_numpy(x), y.clone())
    return bank


class Regrid(Pulse):
    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        commands, groups = records()
        _, v, u, cuts = static(os.environ["STATIC_PULSE"])
        bank = {k: examples(commands, groups[k], k, eval_size) for k in ("id", "novel")}
        bank.update(windows(v, u, cuts, eval_size))
        if train_size:
            bank["train"] = training(commands, groups["train"], seed, train_size)
        return bank


def summary(raw, truth):
    cells, _, _, cuts = static(os.environ["STATIC_PULSE"])
    ids = {k: records()[1][k][0].repeat(4) for k in ("id", "novel")}
    ids.update(dict.fromkeys(GRIDS, cells.repeat(len(cuts))))
    out = {}
    for k, y in truth.items():
        if len(y) not in (4, len(ids[k])) or (
            k in GRIDS and not np.array_equal(y, truth["uniform"])
        ):
            raise ValueError("Unmatched static evaluation")
        out[k] = scores(raw[k], y, ids[k][: len(y)])
        if k in GRIDS and k != "uniform":
            delta = scores(raw[k], raw["uniform"], ids[k][: len(y)])
            out[k].update(
                {
                    "drift_" + name: value
                    for name, value in delta.items()
                    if name == "rmse" or name.startswith("cell")
                }
            )
    return out


@contextmanager
def installed():
    task = Regrid("regrid_pulse", "paths", META + 3, 1, "early_late", "rmse", 0.25)
    with (
        patch.dict(TASKS, {task.name: task}, clear=True),
        patch.dict(DIMS, {task.name: (5, 1)}),
        patch.dict(CLOCK, {task.name: 0.25}),
        patch.object(paths, "GRIDS", ()),
        patch.object(paths, "summarize", summary),
    ):
        yield
