import numpy as np
import pytest
import torch

import planar
import readouts as r
import torus
from harness import TASKS
from harness.tasks import validate_bank
from planar.models import CONTEXTS, RULES, Field


@pytest.mark.parametrize("family", planar.FAMILIES)
def test_merged_intervals_against_unmerged_integration(family):
    x = r.generate(92, "mixed", 5)
    law = planar.system(983, family, "oblique")
    z, y = planar.simulate(x, law)
    actual = x[:, 0, :2].astype(float)
    for token in x.transpose(1, 0, 2):
        for i in (0, 1):
            mask = token[:, 2] == i
            if not mask.any():
                continue
            start = actual[mask][:, [i, 1 - i]]
            t = token[mask, 4].astype(float)
            delta = torus.integrate(start, t, law[i], tol=2e-12)
            delta[:, 0] += t
            actual[mask] += delta[:, [i, 1 - i]]
    np.testing.assert_allclose(actual, z, atol=2e-9, rtol=0)
    np.testing.assert_allclose(y, r.observe(actual, law[2]), atol=2e-8, rtol=0)
    v, w = planar.simulate(r.generate(92, "fine", 5), law)
    np.testing.assert_array_equal(z, v)
    np.testing.assert_array_equal(y, w)


def test_held_deployment_and_reproducibility():
    with planar.installed():
        task = TASKS["planar_shear_unit"]
        data = task.batches(121, 16, 32)
        validate_bank(task, data)
        for k, (x, y) in task.batches(121, 16, 32).items():
            assert torch.equal(x, data[k][0]) and torch.equal(y, data[k][1])
            assert np.array_equal(x.numpy(), r.generate(121, k, len(x)))
    x = data["train"][0].double()
    end = x[:, 0, :2] + torch.stack((1 - x[:, 0, 2], x[:, 0, 2]), -1) * x[..., 4].sum(
        1, keepdim=True
    )
    z = planar.simulate(x.numpy(), planar.system(121, "shear", "unit"))[0]
    assert np.max(abs(z - end.numpy())) > 0.01


@pytest.mark.parametrize("kind", RULES + CONTEXTS)
def test_constant_velocity_causality_and_gradient(kind):
    torch.manual_seed(138)
    with planar.installed():
        net = Field(TASKS["planar_cells_oblique"], 32, kind).double()
    x = torch.from_numpy(r.generate(562, "mixed", 8)).double()
    with torch.no_grad():
        net.sensor.normal_()
        net.offset.normal_(std=0.1)
        drift = (net.base + net.offset)[x[..., 2].long()]
        guess = x[:, :1, :2] + (drift * x[..., 4:]).cumsum(1)
        torch.testing.assert_close(net.states(x), guess, rtol=0, atol=2e-15)
        if kind != "drift":
            net.coef.normal_(std=0.015)
        if kind in CONTEXTS:
            net.controller.net.head[-1].weight.normal_(std=0.1)
            assert (net.path(x) - net.path(x, correction=False)).abs().max() > 0.01
    torch.testing.assert_close(net.path(x)[:, :2], net.path(x[:, :2]), rtol=0, atol=1e-12)
    net(x).square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())


def test_quadrature_convergence_to_shear():
    with planar.installed():
        task = TASKS["planar_shear_unit"]
        nets = [Field(task, 32, t).double() for t in ("field", "refined")]
    x = torch.from_numpy(r.generate(312, "id", 48)).double()
    errors = []
    for net in nets:
        with torch.no_grad():
            k = net.k.tolist().index([1.0, 0.0])
            net.coef[0, k, 1] = 0.25
            keep = x[x[:, 0, 2] == 0]
            t = keep[..., 4].sum(-1)
            goal = keep[:, 0, 1] + 0.25 * t * torch.sinc(t) * torch.cos(
                torch.pi * (2 * keep[:, 0, 0] + t)
            )
            errors.append((net.states(keep)[:, -1, 1] - goal).abs().mean())
    assert 0 < errors[1] < 0.1 * errors[0]
