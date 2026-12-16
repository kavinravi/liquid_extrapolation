"""Test the timing interventions against actual held inputs and checkpoint-compatible nets."""

import json

import pytest
import torch
from torch.nn import functional as F

from basisfit import Basis
from harness import TASKS, evaluation
from hybrids.cells import TwoStage, scan
from longhold import Reclock, staged, treatments, weights
from retrofits import installed
from src.pilot import ROOT


@pytest.mark.parametrize("n", [1, 2, 4, 8])
def test_geometric_mix_including_equal_and_zero_rates(n):
    x = torch.tensor([[0.0, 0.1, 0.1 + 1e-14, 0.6, 100]], dtype=torch.double)
    y = x.flip(1)
    k = torch.arange(1, n + 1, dtype=x.dtype)
    w = torch.softmax(-y[..., None] * (n - k), -1)
    actual = weights(x, y, x.new_full((1, 1), n))
    expected = w @ (-x[..., None] * k).exp().transpose(-1, -2)
    torch.testing.assert_close(actual, expected, atol=1e-14, rtol=1e-14)


def test_local_cascade_matches_ragged_repeats():
    torch.manual_seed(41198)
    cell = TwoStage(12, clock=0.25).double()
    u = torch.randn(2, 6, 12, dtype=torch.double)
    n = torch.tensor([[8, 2, 1, 4, 1, 2], [1, 1, 2, 8, 8, 4]])[..., None]
    dt = (0.21 + 0.09 * torch.rand(n.shape, dtype=u.dtype)) * n
    local = staged(cell, u, dt, n.to(dt), "local")
    for j in range(2):
        copies = n[j, :, 0]
        x = u[j].repeat_interleave(copies, dim=0)
        h = (dt[j] / n[j]).repeat_interleave(copies, dim=0)
        reference = cell(x[None], h[None])[0, copies.cumsum(0) - 1]
        torch.testing.assert_close(local[j], reference, rtol=2e-13, atol=2e-13)
    with pytest.raises(ValueError, match="eight"):
        staged(cell, u, dt, n * 2, "local")


def test_decay_targets_use_per_output_exponential_average():
    torch.manual_seed(741)
    d = 8
    cell = TwoStage(d, clock=0.25).double()
    u = torch.randn(3, 7, d, dtype=torch.double)
    n = u.new_full((3, 7, 1), 4)
    dt = 0.21 + 0.09 * torch.rand(n.shape, dtype=u.dtype)
    repeated = u.repeat_interleave(4, 1)
    step = dt.repeat_interleave(4, 1) / cell.clock
    h = scan(cell.context(repeated), step).unflatten(1, (7, 4))
    mean = h.mean(2)
    raw = cell.response(torch.cat((u, mean), -1))
    rate = raw[..., :d]
    drive = cell.response(torch.cat((u.unsqueeze(-2).expand_as(h), h), -1))[..., d:]
    k = torch.arange(3, -1, -1, dtype=u.dtype)[:, None]
    w = torch.softmax(-(F.softplus(rate) * dt / cell.clock).unsqueeze(2) * k, dim=2)
    expected = scan(torch.cat((rate, (w * drive).sum(2)), -1), dt * n / cell.clock)
    torch.testing.assert_close(
        staged(cell, u, dt * n, n, "decay"), expected, rtol=2e-13, atol=2e-13
    )
    torch.testing.assert_close(
        staged(cell, u, dt * n, n, "mean"),
        scan(raw, dt * n / cell.clock),
        rtol=2e-13,
        atol=2e-13,
    )


@pytest.mark.parametrize("source,method", list(treatments()))
def test_frozen_ordinary_predictions_and_causality(source, method):
    torch.manual_seed(14969)
    cfg = json.loads((ROOT / "configs/retro_pilot.json").read_text())
    spec = cfg["models"]["ridge_" + source]["kwargs"]["spec"]
    with installed(), torch.no_grad():
        task = TASKS["blend_lag"]
        old = Basis(task, 24, spec=spec).double()
        model = Reclock(task, 24, spec=spec, source=source, method=method).double()
        model.load_state_dict(old.state_dict(), strict=True)
        assert not any(p.requires_grad for p in model.parameters())
        bank = task.batches(1847, 6)
        for g in ("id", "equal"):
            probe = bank[g][0].double()
            torch.testing.assert_close(model(probe), old(probe), rtol=1e-11, atol=1e-11)
        x = bank["eight"][0].clone()
        x[:, ::2, -1] /= 8
        x[:, 1::4, -1] /= 2
        assert (model(x.double()) - old(x.double())).abs().max() > 1e-6
        evaluation.check_model(model.float(), task, x)
