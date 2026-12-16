"""One optical response per motion window in the BROAD rotations."""

import json
import os
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from scipy.io import loadmat
from scipy.spatial.transform import Rotation

from harness import TASKS, Task, evaluation
from src.pilot import ROOT
from study.run import file_hash

PERIOD = 7 / 2000
RECORDS = json.loads(Path(__file__).with_name("sources.json").read_text())["files"]
SCHEMES = {
    "id": (256, 16),
    "short": (64, 16),
    "longer": (1024, 16),
    "coarse": (256, 64),
    "fine": (256, 4),
    "repeat": (256, 16),
}
TRIALS = {
    "attitude_dev": {"train": (1,), "slow": (2,)},
    "attitude_eval": {"train": (1, 2, 3), "slow": (4, 5), "fast": (6, 7, 8, 9)},
}


@lru_cache(maxsize=9)
def recording(j):
    if not 1 <= j <= len(RECORDS):
        raise ValueError(j)
    info = RECORDS[j - 1]
    p = Path(os.getenv("BROAD_DIR", ROOT / "results/local/inputs/broad")) / (info["name"] + ".mat")
    if p.stat().st_size != info["bytes"] or file_hash(p) != info["sha256"]:
        raise ValueError(f"Unexpected BROAD file {p}")
    keys = ["movement", "opt_quat", "imu_gyr", "sampling_rate"]
    d = loadmat(p, variable_names=keys, squeeze_me=True)
    motion, q, gyro, rate = (d[k] for k in keys)
    n = len(motion)
    if (
        motion.shape != (n,)
        or not np.isin(motion, (0, 1)).all()
        or q.shape != (n, 4)
        or gyro.shape != (n, 3)
        or abs(rate * PERIOD - 1) > 1e-12
        or not np.isfinite(rate)
        or not np.allclose(np.linalg.norm(q[np.isfinite(q).all(1)], axis=1), 1, rtol=0, atol=1e-8)
    ):
        raise ValueError("Malformed recording")
    v = np.random.default_rng([48017, j]).normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return motion.astype(bool), q, gyro, v.astype(np.float32)


def windows(moving, valid, span):
    runs = np.flatnonzero(np.diff(np.r_[False, moving, False])).reshape(-1, 2)
    starts = [np.arange(a, b - span, span) for a, b in runs]
    idx = np.concatenate(starts) if starts else np.empty(0, dtype=int)
    bad = np.r_[0, np.cumsum(~valid)]
    return idx, bad[idx + span + 1] == bad[idx]


@lru_cache(maxsize=27)
def samples(j, span):
    motion, q, gyro, vectors = recording(j)
    idx, ok = windows(motion, np.isfinite(q).all(1) & np.isfinite(gyro).all(1), span)
    i = idx[ok]
    if not len(i):
        raise ValueError("No valid windows")
    v = vectors[i]
    start, end = (Rotation.from_quat(q[a][:, [1, 2, 3, 0]]) for a in (i, i + span))
    target = end.inv().apply(start.apply(v))
    g = gyro[i[:, None] + np.arange(span + 1)]
    return idx, ok, v, target, (g[:, 1:] + g[:, :-1]) * 0.5


def render(j, scheme):
    span, width = SCHEMES[scheme]
    idx, ok, v, target, g = samples(j, span)
    n = len(v)
    omega = g.reshape(n, -1, width, 3).mean(2)
    if scheme == "repeat":
        omega = np.repeat(omega, 4, axis=1)
        width //= 4
    x = np.zeros((*omega.shape[:2], 8), np.float32)
    y = np.zeros((*omega.shape[:2], 1), np.float32)
    x[:, 0, :3] = v
    x[..., 3:6] = omega
    x[:, -1, 6] = 1
    x[..., 7] = PERIOD * width
    y[:, -1, 0] = target[:, 0]
    return idx[ok], x, y


def panel(trials, scheme, limit=None):
    records = [render(j, scheme) for j in trials]
    return tuple(torch.from_numpy(np.concatenate([r[k][:limit] for r in records])) for k in (1, 2))


def split_name(group, scheme):
    return scheme if group == "slow" else scheme + "_fast"


class AttitudeTask(Task):
    @property
    def length(self):
        return 16

    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        if eval_size not in (4, 2048) or case_seed is not None:
            raise ValueError("Use four windows in preflight and the full records for evaluation")
        trials = TRIALS[self.name]
        bank = {}
        if train_size:
            x, y = panel(trials["train"], "id")
            rng = np.random.default_rng([48019, seed])
            order = np.concatenate(
                [rng.permutation(len(x)) for _ in range(-(-train_size // len(x)))]
            )
            bank["train"] = x[order[:train_size]], y[order[:train_size]]
        for group, numbers in trials.items():
            if group != "train":
                for scheme in SCHEMES:
                    bank[split_name(group, scheme)] = panel(numbers, scheme, eval_size)
        return bank


def summarize(predictions, targets):
    result = {}
    for k, y in targets.items():
        p = predictions[k]
        if np.any(p[:, :-1]) or np.any(y[:, :-1]):
            raise ValueError("Only the last token may be scored")
        target = y[:, -1].astype(float)
        err = p[:, -1].astype(float) - target
        result[k] = dict(
            rmse=np.sqrt(np.mean(err**2)),
            zero=np.sqrt(np.mean(target**2)),
            peak=np.max(abs(err)),
        )
    return result


@contextmanager
def installed():
    tasks = {
        k: AttitudeTask(
            k, "measured", 8, 1, "short_fast" if "fast" in t else "short", "rmse", PERIOD * 16
        )
        for k, t in TRIALS.items()
    }
    with (
        patch.dict(TASKS, tasks, clear=True),
        patch.object(evaluation, "measured", SimpleNamespace(WARM=-1, summarize=summarize)),
    ):
        yield
