import json

import pytest
import torch
from torch.nn import functional as F

from src.evaluate import paired_interval, rollout
from src.models import ARMS, CfC, Transformer
from src.pilot import ROOT, run
from src.tasks import DIMS, generate

torch.set_num_threads(1)


def test_cfc_matches_separate_author_heads_and_gradients():
    torch.manual_seed(11)
    cell = CfC(7).double()
    x = torch.randn(3, 5, 7, dtype=torch.float64, requires_grad=True)
    dt = torch.rand(3, 5, 1, dtype=torch.float64)
    dt[0, 0] = 0
    dt.requires_grad_()
    fused = cell(x, dt)
    w, b = cell.heads.weight.chunk(4), cell.heads.bias.chunk(4)
    ref = []
    hx = torch.zeros_like(x[:, 0])
    for i in range(x.size(1)):
        z = F.silu(cell.backbone(torch.cat((x[:, i], hx), dim=1)))
        f1, f2, a, offset = [F.linear(z, w[j], b[j]) for j in range(4)]
        g = torch.sigmoid(a * dt[:, i] + offset)
        hx = torch.tanh(f1) * (1 - g) + g * torch.tanh(f2)
        ref.append(hx)
    expected = torch.stack(ref, 1)
    torch.testing.assert_close(fused, expected, atol=1e-12, rtol=0)
    assert fused.abs().max() <= 1
    inputs = (x, dt, *cell.parameters())
    probe = torch.randn_like(fused)
    actual_grad = torch.autograd.grad(fused, inputs, probe)
    ref_grad = torch.autograd.grad(expected, inputs, probe)
    for actual, reference in zip(actual_grad, ref_grad, strict=True):
        torch.testing.assert_close(actual, reference, atol=1e-12, rtol=0)
    assert actual_grad[1].abs().sum() > 0


@pytest.mark.parametrize("task", DIMS)
def test_matched_initialization_and_counts(task):
    width = 64
    f, q = DIMS[task]
    expected = 20 * width**2 + (29 + f + q) * width + q
    common = None
    for arm in ARMS:
        torch.manual_seed(123)
        model = Transformer(task, arm, width)
        assert sum(p.numel() for p in model.parameters()) == expected + (
            width if arm == "gru" else 0
        )
        shared = {n: p for n, p in model.named_parameters() if not n.startswith("last.sub.")}
        if common is not None:
            torch.testing.assert_close(shared, common, atol=0, rtol=0)
        common = shared


@pytest.mark.parametrize("task", DIMS)
@pytest.mark.parametrize("arm", ARMS)
def test_causality_shape_gradients_and_row_resets(task, arm):
    x, _ = generate(task, "id", 3, 2)
    model = Transformer(task, arm, 16)
    prediction = model(x)
    assert prediction.shape == (*x.shape[:2], DIMS[task][1])
    prediction.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    changed = x.clone()
    changed[:, 9:] += 100
    torch.testing.assert_close(model(changed)[:, :9], prediction[:, :9])
    torch.testing.assert_close(model(x[1:2]), prediction[1:2])


@pytest.mark.parametrize("task", ["pendulum", "switching"])
def test_free_rollout_ignores_future_observations(task):
    x, y = generate(task, "id", 4, 1)
    q = y.size(-1)
    model = Transformer(task, "cfc", 16)
    expected = rollout(model, x, q)
    torch.testing.assert_close(expected[:, 0], model(x)[:, 0])
    x[:, 1:, :q] = torch.nan
    torch.testing.assert_close(rollout(model, x, q), expected)


def test_paired_interval_direction():
    ones = torch.ones(12)
    zeros = torch.zeros(12)
    assert paired_interval("register", ones, zeros) == [1.0, 1.0]
    assert paired_interval("switching", ones, zeros) == [-1.0, -1.0]


def test_tiny_run_records_reloadable_final_models(tmp_path):
    cfg = json.loads((ROOT / "configs/smoke.json").read_text())
    cfg.update(steps=4, width=8, batch_size=4, eval_size=8)
    folder = tmp_path / "tiny"
    run("register", cfg, "cpu", folder)
    report = json.loads((folder / "metrics.json").read_text())
    assert report["tokens"] == 4 * 4 * 24
    assert set(report["data"]) == {"train", "id", "gap1", "gap2"}
    x, y = generate("register", "id", 8, cfg["seed"])
    for arm in ARMS:
        entry = report["runs"][arm]
        model = Transformer("register", arm, 8)
        model.load_state_dict(torch.load(folder / entry["checkpoint"], weights_only=True))
        acc = (model(x)[:, -1].argmax(-1) == y[:, -1]).float().mean()
        assert acc.item() == entry["metrics"]["id"]["final_accuracy"]
    with pytest.raises(FileExistsError):
        run("register", cfg, "cpu", folder)
