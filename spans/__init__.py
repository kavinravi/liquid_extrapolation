"""Forecast irregular held commands with clocks that vary continuously with duration."""

from contextlib import contextmanager
from dataclasses import asdict
from unittest.mock import patch

import numpy as np
import torch
import blends
import plants
import retrofits
from basisfit import Basis
from contexts import COUNT, META, episodes, response, score
from extension import paths
from folding import Folded, positions
from harness import TASKS, report, runner
from harness.cost import latency, operations
from harness.storage import require
from longhold import attend, staged
from study.models import Relaxation

STAGE = "two_stage_both"
SOURCES = ("swiglu", "gru", "power", "liquid", "affine", STAGE)
CLOCKS = ("binary", "ceil", "clip", "slow", "mean")
EDGES = (1, 2, 4)


def count(d, clock):
    if clock == "binary":
        return retrofits.clock(d, "end")
    if clock == "ceil":
        return torch.ceil(d / 0.325).clamp_min(1)
    if clock == "clip":
        return (d / 0.325).clamp_min(1)
    require(clock in ("slow", "mean"), "Unknown clock")
    return 1 + (d - 0.325).clamp_min(0) / (0.30 if clock == "slow" else 0.25)


def repeated(model, commands, n):
    """Evaluate literal copies, padding after the endpoints to keep computations independent of other rows."""
    copies = n.squeeze(-1).long()
    ends = copies.cumsum(1)
    require((copies >= 1).all() and (copies <= 8).all(), "Expected one to eight copies")
    index = torch.arange(8 * commands.size(1), device=ends.device)
    source = torch.searchsorted(
        ends, index.expand(len(commands), -1).contiguous(), right=True
    )
    source = source.clamp_max(commands.size(1) - 1)
    fine = torch.cat((commands[..., :2], commands[..., 2:] / n), -1)
    out = model.features(fine.gather(1, source.unsqueeze(-1).expand(-1, -1, 3)))
    return out.gather(1, (ends - 1).unsqueeze(-1).expand(-1, -1, out.size(-1)))


def treatments():
    for src in SOURCES:
        for mode in ("binary", "slow"):
            yield src, mode, "end"
        yield src, "binary", "repeat"
    for mode in ("ceil", "clip", "mean"):
        yield STAGE, mode, "end"
    for mode in CLOCKS:
        for method in ("duration", "decay"):
            yield STAGE, mode, method
    yield STAGE, "slow", "average"
    yield STAGE, "ceil", "repeat"


class Span(Basis):
    forward = Folded.forward

    def __init__(self, task, width, *, spec, source, clock, method):
        require((source, clock, method) in treatments(), "Unknown clock treatment")
        super().__init__(task, width, spec=spec)
        self.method = method
        self.clock = clock
        self.requires_grad_(False)

    def query(self, commands):
        net = self.encoder
        dt = commands[..., -1:]
        n = count(dt, self.clock)
        if self.method == "repeat":
            return repeated(self, commands, n)
        step = dt / n
        u = commands[..., :2]
        z = net.embed(torch.cat((u, torch.zeros_like(u), step), -1))
        dist = torch.ones_like(n) if self.method == "duration" else n
        bias = positions(net.slopes, dist.squeeze(-1))
        for block in (net.first, net.last):
            if self.method in ("decay", "average"):
                z = attend(block, z, bias)
                z = z + staged(block.sub.cell, block.sub_norm(z), dt, n, self.method)
            elif isinstance(block.sub, Relaxation):
                z = attend(block, z, bias)
                z = z + block.sub(block.sub_norm(z), dt / net.clock)
            else:
                z = block(z, dt, bias)
        return self.output(net.head(z))


class Irregular(blends.Blend):
    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        require(not train_size, "Frozen checkpoints only")
        case = seed if case_seed is None else case_seed
        kind = self.name.split("_")[1]
        base = episodes(kind, case, eval_size)
        out = {g: base[g] for g in ("id", "longer")}
        x, y = base["longer"]
        rng = np.random.default_rng([69602, case])
        n = eval_size // 2
        a = rng.uniform(1.3, 3.2, n).repeat(2)
        b = rng.uniform(1.1, 2.9, n).repeat(2)
        s = rng.integers(2, size=n).repeat(2)
        s[1::2] = 1 - s[1::2]
        u, m, d = np.moveaxis(x[..., META:].numpy().astype(float), 2, 0)

        def make(dt):
            tokens = x.clone()
            tokens[..., -1] = torch.as_tensor(dt)
            answer = response(kind, u, m, tokens[..., -1].double().numpy(), a, b, s)
            return tokens, torch.from_numpy(answer.astype("f"))[..., None]

        torch.testing.assert_close(y, make(d)[1], atol=0, rtol=0)
        p = np.random.default_rng([153311, case]).random((n, COUNT)).repeat(2, axis=0)
        nodes, weights = np.polynomial.legendre.leggauss(64)
        with patch.multiple(plants, NODES=nodes, WEIGHTS=weights):
            out["four"] = make(2 * d)
            out["eight"] = make(4 * d)
            out["spread"] = make(0.175 * (2.56 / 0.175) ** p)
            out["uniform"] = make(0.175 + (2.56 - 0.175) * p)
            out["alternate"] = make(
                np.where(np.arange(COUNT) % 2, 4 * d, 0.175 + 0.15 * p)
            )
            for k in EDGES:
                out[f"below{k}"] = make(0.325 * k - 0.0001)
                out[f"above{k}"] = make(0.325 * k + 0.0001)
        return out


def summarize(raw, targets):
    scores = {g: score(v, targets[g]) for g, v in raw.items()}
    for k in EDGES:
        above, below = f"above{k}", f"below{k}"
        for field, values in (("change", raw), ("true_change", targets)):
            delta = values[above].astype(float) - values[below]
            scores[above][field] = float(np.mean(delta**2) ** 0.5)
    return scores


def timings(model, example, device):
    row = latency(model, example, device)
    x = example.clone()
    x[..., -1] = 2.4
    cases = {"long": x}
    if type(model) is Basis:
        fine = x.repeat_interleave(8, 1)
        fine[:, 1:, :META] = 0
        fine[..., -1] /= 8
        cases["fine"] = fine
    for name, data in cases.items():
        values = latency(model, data, device)
        row[name + "_ms"] = values["ms"]
        row[name + "_timings"] = values["latency_ms"]
        row[name + "_flops"] = operations(model, data)["forward_flops"]
    return row


@contextmanager
def installed():
    original = report.attempt_row

    def costs(record):
        row = original(record)
        if record["status"] == "ok":
            for key in ("long_ms", "fine_ms", "long_flops", "fine_flops"):
                row[key] = record.get(key, "")
        return row

    with blends.installed():
        active = {
            k: Irregular(**(asdict(t) | {"primary": "spread"}))
            for k, t in TASKS.items()
        }
        with (
            patch.dict(TASKS, active),
            patch.object(paths, "summarize", summarize),
            patch.object(runner, "latency", timings),
            patch.object(report, "attempt_row", costs),
        ):
            yield
