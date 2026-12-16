"""Distill an existing Transformer's response to repeated commands into small FFN branches."""

from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import blends
import plants
from basisfit import Basis, combine
from contexts import COUNT, META, response, score
from extension import paths
from folding import positions
from harness import TASKS, runner
from harness.plan import digest
from harness.storage import read_record, require
from hybrids.cells import TwoStage
from src.models import SwiGLU
from study.models import Relaxation
from study.run import file_hash

EXTRA = {"four": 4, "eight": 8}
CLOCKS = ("raw", "end", "smooth")
CELLS = ("linear", "swiglu", "gru", "affine", "liquid", "fixed", "stages")


def unlabeled(seed, n):
    """Fresh independent random commands. No calibration readings or simulated responses."""
    rng = np.random.default_rng([149703, seed])
    x = np.zeros((n, COUNT, META + 3), dtype="f")
    x[..., META] = rng.uniform(-1, 1, (n, COUNT))
    x[..., META + 1] = rng.integers(2, size=(n, COUNT))
    x[..., META + 2] = rng.uniform(0.35, 0.48, (n, COUNT))
    return torch.from_numpy(x), torch.zeros((n, COUNT, 1))


def extended(kind, seed, x, y):
    """Keep the original pairs and query levels. Score further clocks and literal repeats."""
    rng = np.random.default_rng([69602, seed])
    n = len(x) // 2
    a = rng.uniform(1.3, 3.2, n).repeat(2)
    b = rng.uniform(1.1, 2.9, n).repeat(2)
    s = rng.integers(2, size=n).repeat(2)
    s[1::2] = 1 - s[1::2]

    def answer(cmd):
        return torch.from_numpy(
            response(
                kind, *np.moveaxis(cmd[..., META:].numpy().astype(float), 2, 0), a, b, s
            ).astype("f")
        )[..., None]

    require(torch.equal(y, answer(x)), "Mismatched original device")
    out = {}
    for name, k in EXTRA.items():
        coarse = x.clone()
        coarse[..., -1] *= k / 2
        # Long valve holds need more quadrature nodes. Check against the short-step solver.
        nodes, weights = np.polynomial.legendre.leggauss(64)
        with patch.multiple(plants, NODES=nodes, WEIGHTS=weights):
            target = answer(coarse)
        repeat = coarse.repeat_interleave(k, dim=1)
        repeat[:, 1:, :META] = 0
        repeat[..., -1] /= k
        fine = answer(repeat)
        torch.testing.assert_close(fine[:, k - 1 :: k], target, atol=2e-6, rtol=0)
        out[name] = (coarse, target)
        out["repeat_" + name] = (repeat, fine)
    return out


class Commands(blends.Blend):
    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        bank = super().batches(seed, eval_size, case_seed=case_seed)
        kind = self.name.split("_")[1]
        bank.update(
            extended(kind, seed if case_seed is None else case_seed, *bank["longer"])
        )
        if train_size:
            bank["train"] = unlabeled(seed, train_size)
        return bank


def summarize(raw, targets):
    result = blends.summary(raw, {k: targets[k] for k in blends.GRIDS})
    for g, k in EXTRA.items():
        repeated = "repeat_" + g
        y = targets[g]
        end = raw[repeated][:, k - 1 :: k]
        np.testing.assert_allclose(
            targets[repeated][:, k - 1 :: k], y, atol=2e-6, rtol=0
        )
        result[g] = score(raw[g], y)
        result[repeated] = score(end, y)
    for g, k in (
        ("longer", "equal"),
        ("four", "repeat_four"),
        ("eight", "repeat_eight"),
    ):
        count = 2 if g == "longer" else EXTRA[g]
        diff = raw[g].astype(float) - raw[k][:, count - 1 :: count]
        result[g]["discrepancy"] = float(np.mean(diff**2) ** 0.5)
    return result


class Branch(nn.Module):
    """Parallel correction in the FFN residual. Ordinary inputs are untouched."""

    def __init__(self, width, kind, d=8):
        super().__init__()
        require(kind in CELLS, "Unknown adapter")
        self.kind = kind
        self.down = nn.Linear(width + 1, d)
        self.up = nn.Linear(d, width, bias=False)
        nn.init.zeros_(self.up.weight)
        if kind == "stages":
            self.cell = TwoStage(d, clock=0.25)
        elif kind == "gru":
            self.cell = nn.GRU(d, d, batch_first=True)
        elif kind in ("liquid", "affine", "fixed"):
            self.cell = Relaxation(d, "liquid" if kind == "fixed" else kind)
        elif kind == "swiglu":
            self.cell = SwiGLU(d)
        else:
            self.cell = nn.Identity()

    def forward(self, z, dt):
        x = self.down(torch.cat((z, dt / 0.25), -1))
        if self.kind == "gru":
            v = self.cell(x)[0]
        elif self.kind == "stages":
            v = self.cell(x, dt)
        elif self.kind in ("liquid", "affine", "fixed"):
            v = self.cell(x, torch.ones_like(dt) if self.kind == "fixed" else dt / 0.25)
        else:
            v = self.cell(x)
        return self.up(v) * (dt > 0.325)


def clock(dt, mode):
    if mode == "raw":
        return torch.ones_like(dt)
    if mode == "end":
        return torch.exp2(torch.ceil(torch.log2((dt / 0.325).clamp_min(1))))
    if mode == "smooth":
        return torch.where(dt > 0.325, dt / 0.25, torch.ones_like(dt))
    raise ValueError(mode)


class Graft(Basis):
    def __init__(self, task, width, *, mode, kind=None, parent=None, placement="both"):
        super().__init__(task, width, spec="swiglu")
        require(
            mode in CLOCKS and placement in ("both", "first", "last"),
            "Bad placement or clock",
        )
        self.requires_grad_(False)
        self.mode = mode
        self.parent = parent
        self.branches = nn.ModuleDict()
        if kind is not None:
            require(parent in ("blend_a", "blend_b"), "Missing teacher")
            for name in ("first", "last"):
                if placement in ("both", name):
                    self.branches[name] = Branch(width, kind)

    def query(self, cmd):
        net = self.encoder
        dt = cmd[..., -1:]
        count = clock(dt, self.mode)
        bias = positions(net.slopes, count.squeeze(-1))
        u = cmd[..., :2]
        z = net.embed(torch.cat((u, torch.zeros_like(u), dt / count), -1))
        for name in ("first", "last"):
            block = getattr(net, name)
            if name not in self.branches:
                z = block(z, dt, bias)
                continue
            q, k, v = (
                block.qkv(block.attn_norm(z))
                .unflatten(-1, (3, 4, -1))
                .permute(2, 0, 3, 1, 4)
                .unbind()
            )
            attn = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
            z = z + block.out(attn.transpose(1, 2).reshape_as(z))
            token = block.sub_norm(z)
            z = z + block.sub(token) + self.branches[name](token, dt)
        return self.output(net.head(z))

    def forward(self, x):
        cmd = x[..., META:]
        pred = self.query(cmd)
        if self.training and self.branches:
            with torch.no_grad():
                halves = cmd.repeat_interleave(2, dim=1)
                halves[..., -1] /= 2
                teacher = self.features(halves)[:, 1::2]
            # The harness squares this scalar against zero, yielding mean feature MSE.
            return torch.linalg.vector_norm(pred - teacher, dim=-1, keepdim=True) / 4
        past = x[:, 0, :META].reshape(len(x), COUNT, 4)
        prefix = self.features(past[..., [0, 1, 3]])
        return combine(prefix, pred, past[..., 2:3], self.rule)


def load_teacher(model, folder, key):
    rec = read_record(folder / "record.json")
    path = folder / "weights.pt"
    require(
        rec["status"] == "ok"
        and rec["key"] == key
        and rec["attempt"] == 1
        and rec["trial"] == digest([rec["study"], key, rec["data"]])
        and rec["files"]["weights.pt"] == file_hash(path)
        and rec["updates"] == 2048,
        "Invalid original trial",
    )
    state = torch.load(path, map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    require(
        not unexpected
        and set(missing) == {"branches." + k for k in model.branches.state_dict()},
        "Incompatible frozen teacher",
    )


@contextmanager
def installed():
    original = runner.initialize

    def initialize(task, spec, width, seed, device, expected=None):
        model = original(task, spec, width, seed, device, expected)
        if isinstance(model, Graft) and model.branches:
            require(expected is None, "Adapter already provided")
            key = f"{task.name}/{seed}/ridge_swiglu"
            path = Path("../sweeps") / model.parent / "trials" / key / "attempt-001"
            load_teacher(model, path, key)
        return model

    with (
        blends.installed(),
        patch.dict(TASKS, {k: Commands(**asdict(t)) for k, t in TASKS.items()}),
        patch.object(paths, "summarize", summarize),
        patch.object(runner, "initialize", initialize),
    ):
        yield
