"""Learn a calibrated response while enforcing its limit under a held command."""

from contextlib import contextmanager
from dataclasses import asdict
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

import blends
import plants
from basisfit import combine
from contexts import COUNT, KINDS, META, episodes, score
from dwell import Carry, Interval
from extension import paths
from harness import TASKS
from harness.storage import require
from retrofits import Commands, summarize
from src.tasks import DIMS
from study.models import CLOCK


def stationary(model, commands):
    """Exact feature limit for the interval model with a positive local attention clock."""
    net = model.encoder
    tokens = commands.new_zeros(*commands.shape[:2], 5)
    tokens[..., :2] = commands[..., :2]
    z = raw = net.embed(tokens)
    d = z.size(-1)
    for block in (net.first, net.last):
        # In the limit all attention mass is on the current command.
        qkv = block.qkv
        v = F.linear(block.attn_norm(raw), qkv.weight[-d:], qkv.bias[-d:])
        z = z + block.out(v)
        context = block.sub_norm(z)
        layer = block.sub
        if isinstance(layer, Carry):
            _, _, value, gate = layer.up(block.sub_norm(raw)).chunk(4, -1)
            state = value.tanh()
            if layer.kind not in ("lag", "end"):
                state = state * gate.sigmoid()
            z = z + layer.down(F.silu(layer.read(context)) * state)
        else:
            z = z + layer(context)
    return model.output(net.head(z))


def calibrated(prefix, query, measurements, unit, noise=0.001):
    """Condition on sum of basis weights equal to one, or use ordinary ridge."""
    if not unit and noise == 0.001:
        return combine(prefix, query, measurements, "ridge")
    p, q = prefix.double(), query.double()
    pm = p.mean(-1, keepdim=True) if unit else 0
    qm = q.mean(-1, keepdim=True) if unit else 0
    p, q = p - pm, q - qm
    size = p.size(-1)
    gram = (p @ p.transpose(1, 2)) / size
    eye = torch.eye(p.size(1), dtype=p.dtype, device=p.device)
    a = torch.linalg.solve(gram + noise * eye, measurements.double() - pm)
    return (qm + q @ (p.transpose(1, 2) @ a / size)).to(prefix.dtype)


class Settling(Interval):
    def __init__(self, task, width, *, cell, anchor, unit, noise=0.001):
        super().__init__(task, width, rates="command", cell=cell, both=cell != "swiglu")
        require(noise in (0.001, 0.005**2), "Unknown calibration penalty")
        self.anchor, self.unit, self.noise = anchor, unit, noise

    def features(self, commands):
        raw = super().features(commands)
        if self.anchor:
            return commands[..., :1] + (raw - stationary(self, commands))
        return raw

    def forward(self, x):
        past = x[:, 0, :META].reshape(len(x), COUNT, 4)
        command = past[..., [0, 1, 3]]
        probe = x[..., META:]
        if probe.size(1) == COUNT:
            prefix, query = self.features(torch.cat((command, probe), 0)).chunk(2, 0)
        else:
            prefix, query = self.features(command), self.features(probe)
        return calibrated(prefix, query, past[..., 2:3], self.unit, self.noise)


class Supervised(Commands):
    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        data = super().batches(seed, eval_size, case_seed=case_seed)
        kind = self.name.split("_")[1]
        if train_size:
            data["train"] = episodes(kind, seed, train_size, True)
        x, y = data["eight"]
        nodes, weights = np.polynomial.legendre.leggauss(64)
        with patch.multiple(plants, NODES=nodes, WEIGHTS=weights):
            xx, yy = data["eight_second"] = blends.another(
                kind, x, seed if case_seed is None else case_seed, wide=False
            )
        torch.testing.assert_close(
            xx[:, 0, :META], data["second"][0][:, 0, :META], atol=1e-7, rtol=1e-6
        )
        for m in ("difference", "gain"):
            a, b = blends.READOUTS[m]
            pair = x.clone()
            pair[:, 0, :META] = data[m][0][:, 0, :META]
            data["eight_" + m] = pair, a * y + b * yy
        for g in ("longer", "eight"):
            blank = data[g][0].clone()
            blank[:, 0, 2:META:4] = 0
            data[g + "_blank"] = blank, torch.zeros_like(y)
        return data


def summary(raw, targets):
    metrics = summarize(raw, targets)
    for g in ("eight_second", "eight_difference", "eight_gain"):
        metrics[g] = score(raw[g], targets[g])
    for g, prefix in (("longer", ""), ("eight", "eight_")):
        offset = raw[g + "_blank"].astype(float)
        metrics[g + "_blank"] = {"rms": float(np.mean(offset**2) ** 0.5)}
        for m in ("difference", "gain"):
            a, b = blends.READOUTS[m]
            key = prefix + m
            matched = raw[key].astype(float) + (a + b - 1) * offset
            expected = a * raw[g].astype(float) + b * raw[prefix + "second"].astype(
                float
            )
            metrics[key]["max_residual"] = float(np.max(np.abs(matched - expected)))
            metrics[key]["known_rmse"] = score(matched, targets[key])["rmse"]
    return metrics


@contextmanager
def installed():
    with blends.installed():
        tasks = {}
        for k in KINDS:
            name = "settle_" + k
            tasks[name] = Supervised(
                **(asdict(TASKS["blend_" + k]) | dict(name=name, primary="eight"))
            )
        with (
            patch.dict(TASKS, tasks, clear=True),
            patch.dict(DIMS, {k: (5, 1) for k in tasks}),
            patch.dict(CLOCK, {k: 0.25 for k in tasks}),
            patch.object(paths, "summarize", summary),
        ):
            yield
