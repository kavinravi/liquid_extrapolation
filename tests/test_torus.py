import numpy as np
import pytest
import torch

import torus
from harness import TASKS
from harness.evaluation import score


@pytest.mark.parametrize("family", torus.FAMILIES)
@pytest.mark.parametrize("drift", torus.DRIFTS)
def test_law(family, drift):
    law = torus.system(45991, family, drift)
    rng = np.random.default_rng(45991)
    x = rng.random((64, 2))
    a = rng.random(64)
    b = 2 * rng.random(64)
    exact = torus.target(x, a + b, law)
    numerical = torus.integrate(x, a + b, law, 2e-12)
    np.testing.assert_allclose(exact, numerical, rtol=0, atol=3e-8)
    left = torus.target(x, a, law)
    y = x + left + a[:, None] * [1.0, 0.0]
    right = torus.target(y % 1, b, law)
    np.testing.assert_allclose(exact, left + right, rtol=0, atol=3e-8)
    np.testing.assert_allclose(left + torus.target(y, -a, law), 0, rtol=0, atol=3e-8)
    np.testing.assert_allclose(torus.target(x + np.array([2, -3]), a, law), left, rtol=0, atol=3e-8)
    h = 1e-6
    t = np.full(len(x), h)
    d = (torus.target(x, t, law) - torus.target(x, -t, law)) / (2 * h)
    dx, dy = torus.field(*torch.tensor(x.T), law)
    np.testing.assert_allclose(d, np.column_stack((dx - 1, dy)), atol=5e-9, rtol=0)
    if family in ("shear", "cells", "vortices"):
        u, v = torch.tensor(x.T, requires_grad=True).unbind()
        a, b = torus.field(u, v, law)
        div = (
            torch.autograd.grad(a.sum(), u, retain_graph=True)[0]
            + torch.autograd.grad(b.sum(), v)[0]
            if family != "shear"
            else 0
        )
        np.testing.assert_allclose(div, 0, atol=2e-14)


def test_interface_and_shared_inputs():
    old = dict(TASKS)
    with torus.installed():
        first = TASKS["torus_shear_unit"].batches(45991, 8, 8)
        second = TASKS["torus_coupled_oblique"].batches(45991, 8, 8)
        for split in first:
            assert torch.equal(first[split][0], second[split][0])
        x, y = first["train"]
        assert (x[..., -1] == 1).sum() == 32
        assert not torch.any(y[x[..., -1] == 1].abs() > 1e-12)
        assert not y[..., 2:].any()
        oracle = {s: y.numpy() for s, (_, y) in second.items() if s != "train"}
        assert score(TASKS["torus_coupled_oblique"], second, oracle).primary == 0
    assert TASKS == old
