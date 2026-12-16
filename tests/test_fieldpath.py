"""Subdivision checks for a full Transformer driven by piecewise linear paths."""

from itertools import product
from fractions import Fraction
import numpy as np
import pytest
from scipy.integrate import solve_ivp
import torch

from fieldpath import Forecast, SPECIAL, GENERIC, flow, tokens
from flux import installed
from flux.data import META, PAST, FEATURES
from harness import TASKS
from harness.evaluation import check_model, check_training


def test_constant_velocity_increments_and_recovered_decay():
    z = Fraction(3, 5)
    m = Fraction(4, 5)
    for bend in (-Fraction(17, 20), 0, Fraction(17, 20)):
        b = bend * m * m
        series = [m * (1 - z**n) / (1 + b * z**n) for n in range(17)]
        q = np.asarray([float(v) for v in series[1:]])
        exposure = -np.log(float(z))
        move = torch.full((1, 16, 1), exposure * float(m), dtype=torch.double)
        pred = flow(move, exposure - move, float(bend))
        np.testing.assert_allclose(pred.numpy().ravel(), q, atol=1e-14, rtol=0)
        vals = [17 - 5 * t for t in series]
        diffs = [v - u for u, v in zip(vals[:-1], vals[1:], strict=True)]
        for i in range(len(vals) - 3):
            a, c, d, e = vals[i : i + 4]
            assert (d - a) * (e - c) / ((c - a) * (e - d)) == (1 + z) ** 2 / z
            j, k, h = diffs[i : i + 3]
            delta = k * k - j * h
            assert (delta > 0) - (delta < 0) == (bend > 0) - (bend < 0)


def schedule(fractions):
    rng = np.random.default_rng(961730)
    n = 4
    b = rng.normal(size=(n, PAST + 1)) * 0.004 - 0.05
    h = 5 * b + rng.standard_normal(b.shape) * 0.01
    base = rng.normal(size=(n, 6)) * 0.015 - 0.05
    start = np.column_stack((b[:, -1], base[:, :-1]))
    dt = rng.uniform(3, 15, base.shape)
    step = np.asarray(fractions)
    assert step.min() > 0 and step.sum() == 1
    known = start[..., None] + (base - start)[..., None] * step.cumsum()
    x = np.zeros((n, base.shape[1] * len(step), FEATURES))
    x[:, 0, :META] = np.column_stack((b, h))
    x[..., META : META + 3] = [4.0, 0.0, 7.0]
    x[..., META + 3] = known.reshape(n, -1)
    x[..., META + 4 :] = (dt[..., None] * step).reshape(n, -1, 1)
    return torch.from_numpy(x)


@pytest.mark.parametrize("bend", [-0.85, 0.0, 0.85])
def test_exact_history(bend):
    move = np.array([-0.1, -2.8, 0.3, 0.0, 0.79, -0.45, -1.32, 0.56, 10.0, -4.0])
    leak = np.array([0.0, 0.0, 0.2, 0.1, 0.1, 0.25, 1.3, 0.0, 0.1, 0.0])
    x, y = [torch.tensor(v[None, :, None], requires_grad=True) for v in (move, leak)]
    p = flow(x, y, bend)
    a = 0.0
    for i, (d, h) in enumerate(zip(move, leak, strict=True)):
        u = abs(d) + h
        m = d / u
        k = m * bend

        def drift(t, state):
            return u * (m - state) * (1 + k * state) / (1 + k * m)

        v = solve_ivp(drift, (0, 1), [a], atol=1e-13, rtol=1e-13, method="DOP853")
        assert v.success
        a = v.y[0, -1]
        assert abs(a - p[0, i, 0].item()) < 1e-11
    assert p.abs().max() <= 1
    torch.testing.assert_close(flow(-x, y, bend), -p)
    torch.testing.assert_close(flow(x * 0, y * 0, bend), torch.zeros_like(p))
    assert torch.autograd.gradcheck(
        lambda a, b: flow(a, b, bend), (x[:, :3], y[:, :3]), fast_mode=True
    )


@pytest.mark.parametrize("cell", ("swiglu", *SPECIAL, *GENERIC))
@pytest.mark.parametrize("rule", ("direct", "ridge"))
def test_network_invariance(cell, rule):
    with installed():
        torch.manual_seed(961731)
        t = TASKS["flux_dense_3c92"]
        model = Forecast(t, 16, cell=cell, rule=rule, both=cell != "swiglu").double()
    coarse = schedule([1])
    split = schedule([0.125, 0.375, 0.5])
    local = tokens(coarse, False)[0][:, PAST + 1 :]
    z = tokens(split, False)[0][:, PAST + 1 :]
    torch.testing.assert_close(
        z, local.repeat_interleave(3, dim=1), atol=1e-12, rtol=1e-12
    )
    p, q = model(coarse), model(split)[:, 2::3]
    if cell == "frozen":
        assert (p - q).abs().max() > 1e-6
    else:
        torch.testing.assert_close(p, q, atol=3e-10, rtol=1e-10)
    p.square().mean().backward()
    assert all(
        v.grad is not None and torch.isfinite(v.grad).all() for v in model.parameters()
    )


@pytest.mark.parametrize("attn", ("mass", "index", "context"))
def test_attention_and_causality(attn):
    with installed():
        t = TASKS["flux_fast_3c92"]
        torch.manual_seed(961732)
        net = Forecast(t, 16, cell="positive", attention=attn)
        x = schedule([1]).float()
        check_training(net, t, x)
        check_model(net, t, x)
        change = (net(x) - net(schedule([0.25, 0.75]).float())[:, 1::2]).abs().max()
        if attn == "mass":
            assert change < 1e-5
        else:
            assert change > 1e-5


def test_matched_parameters():
    with installed():
        t = TASKS["flux_dense_3c92"]
        sizes = set()
        for cell, rule in product(("swiglu", *SPECIAL, *GENERIC), ("direct", "ridge")):
            model = Forecast(t, 32, cell=cell, rule=rule)
            sizes.add(sum(p.numel() for p in model.parameters()))
    assert len(sizes) == 1
