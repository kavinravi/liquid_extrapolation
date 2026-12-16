"""One scalar end label on a fixed nine-command schedule. The physical basis is hidden."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch

import readouts
from harness import TASKS

from .laws import ORDERS, PROBES, chain, letters, transitions

SYSTEMS = ("plus", "minus", "lossless", "lossy", "rotation", "decay")
SWAPS = ("ACBABACBC", "ACBABCBAC", "ACBACBABC", "ACBCBABAC")
SPLITS = (
    "train",
    "id",
    "probe",
    "reverse",
    "early",
    "long",
    "swap",
    "held",
    "mixed",
    "chain",
    "fine",
)


def system(seed, name):
    """Return an orthogonal basis, block generators, scalar damping and the probe."""
    if name not in SYSTEMS:
        raise ValueError(name)
    rng = np.random.default_rng([57001, seed])
    basis = np.linalg.qr(rng.normal(size=(4, 4)))[0]
    index = int(name in ("lossless", "lossy", "decay"))
    probe = PROBES[index]
    rates = rng.uniform(0.65, 1, 4)
    decay = np.zeros(3)
    if name in ("rotation", "decay"):
        basis = np.linalg.qr(rng.normal(size=(3, 4, 4)))[0]
        gen = np.zeros((3, 4, 4))
        gen[:, 1, 0] = rates[:3]
        gen[:, 3, 2] = rng.uniform(0.2, 0.55, 3)
        gen -= gen.swapaxes(-1, -2)
        if name == "decay":
            decay = rng.uniform(0.02, 0.08, 3)
    else:
        if name == "minus":
            rates[2] *= -1
        if name == "lossless":
            rates[3] = 0.0
        gen = chain(probe, bool(index), rates[: len(probe)])
    return basis, gen, decay, probe


def physical(law):
    basis, gen, decay, _ = law
    dense = basis @ gen @ basis.swapaxes(-2, -1) - decay[:, None, None] * np.eye(4)
    sensor = basis[:, 0] if basis.ndim == 2 else basis[0].sum(axis=1) / 2
    return dense, sensor


def observe(x, law):
    basis, gen, decay, _ = law
    cmds = x[..., 4:7].argmax(-1)
    dt = x[..., -1].astype(float)
    # Stay in the common eigenplanes when available, preserving exact hidden-pair equality.
    shared = basis.ndim == 2
    sensor = np.eye(4)[0] if shared else physical(law)[1]
    col = np.broadcast_to(sensor, (len(x), 4))
    for a, t in zip(cmds.T[::-1], dt.T[::-1], strict=True):
        step = transitions(gen, a, t)
        if not shared:
            step = (basis[a] @ step @ basis[a].swapaxes(-2, -1)) * np.exp(-decay[a] * t)[
                :, None, None
            ]
        col = np.einsum("nij,nj->ni", step, col)
    if shared:
        col = col @ basis.T
    return np.sum(x[:, 0, :4] * col, axis=1)


def matched(cmd, times):
    """Read each command's three durations by occurrence in this order."""
    occurrence = np.eye(3, dtype=int)[cmd].cumsum(1) - 1
    slot = np.take_along_axis(occurrence, cmd[..., None], axis=2)[..., 0]
    return times[np.arange(len(cmd))[:, None], cmd, slot]


def generate(seed, order, probe, split, n):
    source = {
        "swap": "id",
        "early": "probe",
        "long": "probe",
        "reverse": "probe",
        "fine": "mixed",
    }.get(split, split)
    rng = np.random.default_rng([57007, seed, SPLITS.index(source)])
    z = rng.normal(size=(n, 4))
    z *= 2 / np.linalg.norm(z, axis=1, keepdims=True)
    if source in ("train", "id"):
        times = rng.uniform(0.1, 1.55, (n, 3, 3))
        cmd = (
            np.stack([letters(w) for w in SWAPS])[rng.permutation(np.arange(n) % 4)]
            if split == "swap"
            else np.broadcast_to(letters(order), (n, len(order)))
        )
        t = matched(cmd, times)
    elif source == "probe":
        cmd = np.broadcast_to(letters(probe), (n, len(probe)))
        t = rng.uniform(1, 1.55, cmd.shape).astype("f")
        if split == "reverse":
            cmd, t = cmd[:, ::-1], t[:, ::-1]
        t *= {"early": 0.25, "long": 3}.get(split, 1)
    elif source == "held":
        cmd = np.repeat(rng.permutation(np.arange(n) % 3)[:, None], 2, 1)
        t = rng.uniform(0.1, 1.55, cmd.shape)
    else:
        blocks = 3 if split == "chain" else 1
        cmd = (rng.random((n, blocks, 9)).argsort(axis=2) // 3).reshape(n, -1)
        t = rng.uniform(0.1, 1.55, cmd.shape).astype("f")
        if split == "fine":
            cmd, t = cmd.repeat(2, axis=1), (t / 2).repeat(2, axis=1)
    x = np.zeros((*cmd.shape, 9), dtype="f")
    x[:, 0, :4] = z
    x[..., 4:7] = np.eye(3)[cmd]
    x[:, -1, 7] = 1
    x[..., 8] = t
    return x


class Task(readouts.ReadoutTask):
    @property
    def length(self):
        return 9

    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        if case_seed not in (None, seed):
            raise ValueError("Each system has its own draw")
        _, name, order = self.name.split("_")
        law = system(seed, name)
        bank = {}
        for split in SPLITS:
            n = train_size if split == "train" else eval_size
            if n:
                x = generate(seed, ORDERS[order], law[-1], split, n)
                y = np.zeros((*x.shape[:2], 1), dtype="f")
                y[:, -1, 0] = (
                    bank["mixed"][1][:, -1, 0].numpy() if split == "fine" else observe(x, law)
                )
                bank[split] = torch.from_numpy(x), torch.from_numpy(y)
        return bank


@contextmanager
def installed():
    tasks = {
        name: Task(name, "measured", 9, 1, "probe", "rmse")
        for system_name in SYSTEMS
        for design in ORDERS
        for name in [f"motifs_{system_name}_{design}"]
    }
    with readouts.installed(), patch.dict(TASKS, tasks, clear=True):
        yield
