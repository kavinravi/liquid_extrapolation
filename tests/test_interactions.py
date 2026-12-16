from unittest.mock import patch

import numpy as np
import pytest
import torch

import interactions as ir
from evidence.models import filter_path
from scripts import interaction_scores as calc
from scripts.rank_test import arrival, mid, ranks


@pytest.mark.parametrize("law", ir.LAWS)
def test_laws_and_deployment(law):
    x, w, s = calc.grid(law, 64)
    assert np.allclose(w @ s**2, 1)
    residual = (w * np.tanh(0.64 * s)).reshape(64, 64)
    assert abs(residual.sum(1)).max() < 1e-14
    assert (abs(residual.sum(0)).max() > 1e-5) == (law == "single")
    with (
        ir.installed(),
        patch.object(calc.original, "generate", ir.generate),
        patch.object(calc.original, "grid", calc.grid),
    ):
        task = ir.TASKS["feature_" + law]
        bank = task.batches(138, 4, 4)
        truth = calc.verify(law, 138, bank)
        a = truth["weak_raw4"].transpose(2, 1, 0).astype(float)
        # The reference implementation operates on ternary axes in a different order.
        for label, answer in (
            ("rank4", mid(ranks(a, 64), 64)),
            ("arrival", mid(arrival(a, [64])[64], (np.arange(256) % 64 + 1)[:, None])),
        ):
            np.testing.assert_array_equal(
                truth["weak_" + label], answer.transpose(2, 1, 0).astype("f")
            )
        torch.manual_seed(471)
        net = ir.model(task, 12, degree=8)
        with torch.no_grad():
            net.base.table.uniform_(-0.05, 0.05)
            pred = {k: net(v[0]).numpy() for k, v in bank.items() if k != "train"}
        row, arrays = calc.measure(net, law, bank, truth, pred, 4)
        assert row["weak_cpu_gap"] == 0 and len(arrays) == 14
        assert abs(row["mean"]) < 1e-13
        if law == "single":
            assert abs(row["correlation"]) < 1e-13


def test_projection_and_init():
    torch.manual_seed(62)
    x, w, s = calc.grid("poly", 64)
    net = ir.Series(8, False).double()
    y = net(x).detach().numpy().ravel()
    p = (w * y).reshape(64, 64)
    for axis in (0, 1):
        np.testing.assert_allclose(p.sum(axis), 0, atol=1e-14)
    np.testing.assert_allclose(
        w @ y**2, net.weight.detach().square().sum().item(), atol=1e-12, rtol=0
    )
    with torch.no_grad():
        net.weight.zero_()
        net.weight[2, 2] = 1
        np.testing.assert_allclose(net(x).numpy().ravel(), s, atol=1e-13)
    with ir.installed():
        task = ir.TASKS["feature_single"]
        shared = []
        for kwargs in ({}, {"full": True}, {"table": False}, {"table": False, "rule": "liquid"}):
            torch.manual_seed(118)
            shared.append(ir.model(task, 16, **kwargs).score.double()(x[:16]))
        for v in shared[1:]:
            torch.testing.assert_close(v, shared[0], atol=0, rtol=0)


def test_feedback_and_derivative():
    torch.manual_seed(33)
    u = torch.randn(4, 17, 5, dtype=torch.double, requires_grad=True)
    r = torch.randn_like(u, requires_grad=True)
    h = (0.05 + torch.rand_like(u)).requires_grad_()
    ref = filter_path(u, (-torch.nn.functional.softplus(r) * h).exp(), "feedback")
    y = ir.log_feedback(u, r, h)
    torch.testing.assert_close(y, ref, atol=1e-12, rtol=0)
    for a, b in zip(
        torch.autograd.grad(y.sum(), (u, r, h)),
        torch.autograd.grad(ref.sum(), (u, r, h)),
        strict=True,
    ):
        torch.testing.assert_close(a, b, atol=2e-12, rtol=0)
    u = torch.tensor([[[70.0], [-70.0], [0.0]]], requires_grad=True)
    r = torch.full_like(u, -100.0, requires_grad=True)
    assert not torch.isfinite(filter_path(u, torch.ones_like(u), "feedback")).all()
    y = ir.log_feedback(u, r, torch.ones_like(u))
    assert y[0, 1, 0] < -0.99 and torch.isfinite(y).all()
    assert all(torch.isfinite(v).all() for v in torch.autograd.grad(y.sum(), (u, r)))
