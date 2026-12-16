"""Train on individual voltage changes. Test a difference signal with the levels hidden."""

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

GRIDS = ("ordinary", "novel", "rapid")
ENDS = np.array([0, 5, 10, 20, 30, 40, 45, 50, 55, 60, 70, 80, 90, 120, 130, 160])
EDGES = np.r_[1:5, 0, 6:8, 5, 9:15, 8, 16:24, 15]


@lru_cache(maxsize=1)
def rapid(path):
    data = Path(path).read_bytes()
    if (
        hashlib.sha256(data).hexdigest()
        != "61e88b470e2560f90e83fd94fab3a31711935c747ffa713ac6ad8db795bd0562"
    ):
        raise ValueError("Wrong Rapid archive")
    raw = zlib.decompress(data[117:-16], -15)
    if (
        hashlib.sha256(raw).hexdigest()
        != "3569776f2af2e8d4fb2983db5fde75b149e74b635190378c634b0454f557abcb"
    ):
        raise ValueError("Wrong Rapid file")
    reader = csv.reader(io.StringIO(raw.decode()))
    labels = [f"{k}_{i / 10:.1f}s" for k in ("voltage", "current") for i in range(161)]
    if next(reader) != [
        "",
        "soc",
        "temperature",
        "rate",
        "direction",
        *labels,
        "measurement_id",
        "cell_id",
    ]:
        raise ValueError("Wrong Rapid columns")
    ids, direction, u, v = zip(
        *((r[-1], r[4], r[166:-2], r[5:166]) for r in reader), strict=True
    )
    cells = set(ids)
    if (
        len(ids) != 4387
        or set(direction) != {"charge", "discharge"}
        or hashlib.sha256("\n".join(sorted(cells)).encode()).hexdigest()
        != "b91d6729c11383b71bca6c6eb0b240eb04412693ad74f5b1310fa209b2ed671d"
    ):
        raise ValueError("Wrong Rapid records")
    train, _, test = split(cells)
    u, v = np.asarray(u, float), np.asarray(v, float)
    if not (np.isfinite(u).all() and np.isfinite(v).all()):
        raise ValueError("Invalid Rapid measurements")
    code = (np.asarray(direction) == "discharge").astype(int)
    nominal = templates(u, code, np.isin(ids, train))[:, ENDS]
    if not (nominal == np.r_[0, -np.ones(5), np.zeros(6), 1, 1, 0, 0]).all():
        raise ValueError("Rapid template changed")
    rows = np.flatnonzero(np.isin(ids, test))
    if len(rows) != 1297:
        raise ValueError("Wrong Rapid test population")
    return (
        np.asarray([test.index(ids[i]) for i in rows]),
        code[rows],
        v[rows][:, ENDS],
        nominal[0],
    )


def rapid_bank(v, u):
    dt = np.diff(ENDS, prepend=-10) / 80
    value = 10 * (v - v[:, COUNT - 1 : COUNT])
    x = np.zeros((len(v), 4, META + 3), dtype="f")
    history = x[:, 0, :META].reshape(-1, COUNT, 4)
    history[..., 0] = u[:COUNT]
    history[..., 2] = value[:, :COUNT]
    history[..., 3] = dt[:COUNT]
    x[..., META] = u[COUNT:]
    x[..., -1] = dt[COUNT:]
    return torch.from_numpy(x), torch.from_numpy(value[:, COUNT:, None].astype("f"))


def relative(pair):
    x, y = pair
    x[:, 0, 1:META:4] = 0
    x[..., META + 1] = 0
    return x, y


def partners(owners, code, key):
    result = np.full(len(owners), -1)
    for i, j in enumerate(EDGES):
        for c in np.unique(code):
            rng = np.random.default_rng([85802, GRIDS.index(key), i, int(c)])

            def shuffled(k):
                return rng.permutation(np.flatnonzero((owners == k) & (code == c)))

            a, b = shuffled(i), shuffled(j)
            if not len(a) or not len(b):
                raise ValueError("Unmatched device")
            result[a] = np.resize(b, len(a))
    if (
        (result < 0).any()
        or not np.array_equal(code, code[result])
        or not np.array_equal(EDGES[owners], owners[result])
    ):
        raise ValueError("Invalid edges")
    return result


def layout(key, small):
    if key == "rapid":
        owners, code, _, _ = rapid(os.environ["RAPID_FILE"])
        n = 1
    else:
        owners, code, _ = records()[1][key]
        n = 4
    idx = partners(owners, code, key)
    other = (idx[:, None] * n + np.arange(n)).ravel()
    owners = owners.repeat(n)
    all_rows = np.arange(len(other))
    if small:
        # The four-row harness probe needs both members of two complete pairs.
        rows = np.r_[all_rows[:2], other[:2]]
        return rows, owners[rows], np.arange(2), np.arange(2, 4)
    return all_rows, owners, all_rows, other


def difference(x, y, a, b):
    r = slice(2, META, 4)
    if not torch.equal(x[a, :, META:], x[b, :, META:]) or any(
        not torch.equal(x[a, 0, j:META:4], x[b, 0, j:META:4]) for j in (0, 1, 3)
    ):
        raise ValueError("Different commands across traces")
    q = x[a].repeat_interleave(2, 0)
    d = x[a, 0, r] - x[b, 0, r]
    q[::2, 0, r], q[1::2, 0, r] = d, -d
    z = y[a] - y[b]
    return q, torch.stack((z, -z), 1).flatten(0, 1)


class Gap(Pulse):
    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        u, groups = records()
        small = eval_size == 4
        bank = {"id": relative(examples(u, groups["id"], "id", eval_size))}
        if self.name == "gap_transfer":
            for key in GRIDS:
                rows, _, a, b = layout(key, small)
                if key == "rapid":
                    x, y = rapid_bank(*rapid(os.environ["RAPID_FILE"])[2:])
                else:
                    x, y = relative(
                        examples(u, groups[key], "coarse" if key == "ordinary" else key)
                    )
                if not small and eval_size < 2 * len(x):
                    raise ValueError("Require complete signed pairs")
                bank[key] = x[rows], y[rows]
                bank["gap_" + key] = difference(*bank[key], a, b)
        if train_size:
            bank["train"] = relative(training(u, groups["train"], seed, train_size))
        return bank


def paired_scores(pred, y, cells, separate):
    if not np.array_equal(y[::2], -y[1::2]) or len(cells) != len(y) // 2:
        raise ValueError("Asymmetric targets")
    # Work in mV after differencing the two raw forecasts.
    p, q = pred[::2].astype(float) * 100, pred[1::2].astype(float) * 100
    target = y[::2].astype(float) * 100
    odd = (p - q) / 2
    err = (p - target) ** 2 / 2 + (q + target) ** 2 / 2
    square = (odd - target) ** 2
    if not np.allclose(err, square + ((p + q) / 2) ** 2, rtol=1e-10, atol=1e-10):
        raise ValueError("Broken sign decomposition")

    def wrong(h):
        return (1 - np.sign(h) * np.sign(target)) / 2

    s = np.asarray(separate, dtype=float) * 100
    delta = ((p - s) ** 2 + (q + s) ** 2) / 2
    _, idx, counts = np.unique(cells, return_inverse=True, return_counts=True)
    result = {}
    for name, values in (
        ("rmse", err),
        ("odd", square),
        ("zero", target**2),
        ("order", (wrong(p) + wrong(-q)) / 2),
        ("odd_order", wrong(odd)),
        ("discrepancy", delta),
        ("separate", (s - target) ** 2),
    ):
        by_edge = np.bincount(idx, weights=values.mean((1, 2))) / counts
        if name not in ("order", "odd_order"):
            by_edge = np.sqrt(by_edge)
        result[name] = by_edge.mean()
        if name not in ("discrepancy", "separate"):
            result.update({f"{name}{i:02d}": v for i, v in enumerate(by_edge)})
    return result


def summary(raw, truth):
    cells = records()[1]["id"][0].repeat(4)
    out = {"id": scores(raw["id"], truth["id"], cells[: len(raw["id"])])}
    for key in GRIDS:
        if key not in truth:
            continue
        _, ids, a, b = layout(key, len(raw[key]) == 4)
        out[key] = scores(raw[key], truth[key], ids)
        tag = "gap_" + key
        if not np.array_equal(truth[tag][::2], truth[key][a] - truth[key][b]):
            raise ValueError("Mismatched endpoints")
        p = raw[key].astype(float)
        out[tag] = paired_scores(raw[tag], truth[tag], ids[a], p[a] - p[b])
    return out


@contextmanager
def installed():
    tasks = {
        k: Gap(k, "paths", META + 3, 1, p, "rmse", 0.25)
        for k, p in (("gap_cal", "id"), ("gap_transfer", "gap_rapid"))
    }
    with (
        patch.dict(TASKS, tasks, clear=True),
        patch.dict(DIMS, {n: (5, 1) for n in tasks}),
        patch.dict(CLOCK, {n: 0.25 for n in tasks}),
        patch.object(paths, "GRIDS", ()),
        patch.object(paths, "summarize", summary),
    ):
        yield
