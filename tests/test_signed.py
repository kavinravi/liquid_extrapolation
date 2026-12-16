import itertools
import math

import numpy as np
import pytest
import torch

import signed as sg
from harness.plan import load_config
from scripts.signed_scores import grid, moments


@pytest.mark.parametrize("name", sg.SYSTEMS)
def test_signed_law_and_reference(name):
    law, rate, power = sg.SYSTEMS[name]
    x, signs, draws, flips = sg.generate(name, 352, 8, "train")
    key, log, root, product, u, v, h = x.astype(float).T
    np.testing.assert_array_equal(h, np.broadcast_to(h[0], h.shape))
    assert sorted(h[0]) == [sg.H0] * 4 + [2 * sg.H0] * 4
    np.testing.assert_allclose(log, np.log(h / sg.H0))
    np.testing.assert_allclose(root**2, h)
    np.testing.assert_array_equal(root * key, product)
    np.testing.assert_array_equal(key.T, sg.readings(name, h.T, draws, flips)[0])
    np.testing.assert_array_equal(signs, sg.readings(name, h.T, draws, flips)[1])
    # Enumerate sign paths, integrating out the unused suffix.
    for j in range(1, 6):
        paths = np.array(list(itertools.product((-1, 1), repeat=j)))
        a = np.exp(-rate * h[1:j, 0])
        pr = np.prod(1 + a * paths[:, 1:] * paths[:, :-1], axis=1)
        d = sg.amplitude(h[:j, 0], power) * sg.response(law, u[:j, 0], v[:j, 0])
        pr *= np.prod(1 + paths * key[:j, 0] * np.tanh(d), axis=1)
        np.testing.assert_allclose(
            sg.posterior(name, x)[0, j - 1], pr @ paths[:, -1] / pr.sum(), atol=1e-14
        )
    nodes, w, target = grid(name, 48)
    np.testing.assert_allclose(
        sg.response(law, nodes[:, 0].numpy(), -nodes[:, 1].numpy()), -target, atol=1e-14
    )
    assert abs((w * np.tanh(target)).reshape(48, 48).sum(1)).max() < 1e-14


@pytest.mark.parametrize("strength", [0, 0.5, 1, 2, "learn"])
def test_strength_path(strength):
    torch.manual_seed(421)
    node = sg.Scalar(strength).double()
    x = torch.randn(5, 16, 7, dtype=torch.double)
    x[..., -1] = 0.002 + 0.1 * torch.rand_like(x[..., -1])
    x.requires_grad_()
    y = node(x)
    r, c = node.coefficients()
    z = torch.zeros_like(x[:, 0, -1])
    seq = []
    for obs in x.unbind(1):
        a = (-r * obs[..., -1]).exp()
        z = obs[..., -2] + (torch.atanh(a * (c * z).tanh()) / c if strength else a * z)
        seq.append(z.tanh())
    ref = torch.stack(seq, 1).unsqueeze(-1)
    torch.testing.assert_close(y, ref, atol=1e-12, rtol=0)
    for grad, truth in zip(
        torch.autograd.grad(y.sum(), (x, node.table), retain_graph=True),
        torch.autograd.grad(ref.sum(), (x, node.table)),
        strict=True,
    ):
        torch.testing.assert_close(grad, truth, atol=2e-11, rtol=0)


@torch.no_grad()
def test_signed_model_and_statistics():
    with sg.installed():
        cfg = load_config("configs/signed_pilot.json")
        assert list(sg.TASKS) == cfg["tasks"] and len(cfg["models"]) == 16
        name = "signed_mix0"
        task = sg.TASKS[name]
        bank = task.batches(46, 8, 8)
        assert bank["train"][1].abs().min() == 1
        x, y = (v.double() for v in bank["uneven"])
        net = sg.model(task, 32).double()
        net.score.weight.zero_()
        for (i, j), s in zip([(0, 0), (2, 0), (1, 1)], [1, 1, -1], strict=True):
            net.score.weight[i, j] = s * sg.G / math.sqrt(3) / 2
        _, r, p = sg.SYSTEMS[name]
        net.score.exponent.fill_(np.arctanh(4 * (p - 0.5)) / 4)
        net.base.table.fill_(np.log(np.expm1(r - 0.05)) / 8)
        torch.testing.assert_close(net(x), y, atol=5e-8, rtol=0)
        row = moments(name, net, 48)
        assert row["score_rmse"] < 1e-14 and abs(row["correlation"] - 1) < 1e-13
        assert row["power"] == p and row["strength"] == 1
        with pytest.raises(ValueError):
            sg.model(task, 32, rule="gru", strength="learn")


def test_pivot_inventory():
    from collections import Counter
    from harness.plan import assignment
    from scripts.evidence_contrasts import signed

    with sg.installed():
        cfg = load_config("configs/signed_replication.json")
    groups = list(signed(cfg["models"]))
    assert Counter(g for g, _, _ in groups) == dict(
        pivot=25, late=8, early=4, scalar=6, fast=3, speed=3, learn=2
    )
    assert len({frozenset((a, b)) for _, a, b in groups}) == len(groups) == 51
    assert {arm for _, a, b in groups for arm in (a, b)} == set(cfg["models"])
    assert sum(assignment(t, s, 2) for t in cfg["tasks"] for s in cfg["seeds"]) == 48


@pytest.mark.parametrize("beta,scale", [(0, 4), (0.5, 1), (0.5, 4), (1, 1), (1, 4)])
def test_pivot_preserves_functions(beta, scale):
    import pivot

    with sg.installed():
        task = sg.TASKS["signed_curve1"]
        x = task.batches(2633, 8, 8)["train"][0].double()
        torch.manual_seed(831)
        a = sg.model(task, 32).double()
        torch.manual_seed(831)
        b = pivot.model(task, 32, beta=beta, scale=scale).double()
        torch.testing.assert_close(a(x), b(x), atol=0, rtol=0)
        with torch.no_grad():
            a.score.exponent.fill_(0.3)
            b.score.exponent.fill_(0.3)
            b.score.weight.mul_(2 ** (beta * (float(a.score.power()) - 0.5)))
        torch.testing.assert_close(a(x), b(x), atol=2e-14, rtol=0)
        for h in (sg.H0, 2 * sg.H0):
            z = x[x[:, 0, -1] == h]
            g = torch.autograd.grad(b(z).sum(), b.score.exponent)[0]
            if beta == math.log2(h / sg.H0):
                assert g.abs() < 1e-13
            else:
                assert g.abs() > 1e-6
