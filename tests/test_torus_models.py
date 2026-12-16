import math

import numpy as np
import pytest
import torch
from scipy.integrate import solve_ivp

import torus
from charted import OrbitModel
from orbits import SCALE
from torus.models import Flexible, Line


def task():
    return torus.Task("torus_shear_oblique", "paths", 5, 4, "short", "rmse")


def initialize(model):
    with torch.no_grad():
        g = torch.Generator().manual_seed(45992)
        for p in model.parameters():
            p.normal_(std=0.01, generator=g)
    return model


@pytest.mark.parametrize("rule", ("mean", "tangent", "iterate"))
def test_exact_for_shear_with_unknown_drift(rule):
    model = Line(task(), 32, rule=rule, steps=1).double()
    law = torus.system(45991, "shear", "oblique")
    _, c, d, p, w = law
    with torch.no_grad():
        model.offset.copy_(torch.tensor([c - 1, d], dtype=torch.double))
        for j, a in enumerate((0.18, 0.115, 0.08, 0.055), 1):
            angle = math.tau * p[j - 1, 0]
            model.raw[(model.k == torch.tensor([j, 0])).all(1), :, 1] = (
                torch.tensor([math.sin(angle), math.cos(angle)], dtype=torch.double)
                * a
                * w[j - 1]
                * j
            )
    rng = np.random.default_rng(45992)
    x = rng.random((100, 2))
    t = rng.random(100) * 3
    out = model.main(torch.tensor(x), torch.tensor(t[:, None])) / SCALE
    np.testing.assert_allclose(out.detach(), torus.analytic(x, t, law), atol=5e-15)
    out.square().sum().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())


def test_flexible_coordinate_derivative_and_identity():
    a = initialize(Flexible(task(), 32, frame="learned", steps=2).double())
    b = Flexible(task(), 32, frame="physical", steps=2).double()
    b.load_state_dict(a.state_dict())
    x = torch.tensor([[0.17, 0.81], [0.56, 0.19]], dtype=torch.double)

    def chart(z):
        return torch.cat(a.coords(z)[1:], -1)

    z, v = torch.autograd.functional.jvp(chart, x, b.perturbation(x) + b.unit)
    torch.testing.assert_close(v, a.perturbation(z) + a.unit, atol=1e-13, rtol=1e-12)
    for net in (a, b):
        r = torch.zeros((len(x), 1), dtype=x.dtype)
        _, j = torch.autograd.functional.jvp(lambda t: net.main(x, t), r, torch.ones_like(r))
        torch.testing.assert_close(j / SCALE, b.perturbation(x), atol=1e-12, rtol=1e-12)
    with torch.no_grad():
        a.chart.raw.zero_()
        t = torch.tensor([[0.8], [1.4]], dtype=x.dtype)
        torch.testing.assert_close(a.main(x, t), a.field.main(x, t), atol=1e-13, rtol=1e-12)


@pytest.mark.parametrize(
    "rule,minimum", (("mean", 1.85), ("tangent", 1.85), ("iterate", 1.85), ("rk4", 3.7))
)
@torch.no_grad()
def test_convergence_and_identical_weights(rule, minimum):
    base = initialize(OrbitModel(task(), 32, frame="fourier", steps=2).double())
    model = Line(task(), 32, rule=rule, steps=2).double()
    model.load_state_dict(base.state_dict())
    x = torch.tensor([0.52, 0.18], dtype=torch.double)
    t = torch.tensor([0.7], dtype=torch.double)
    sol = solve_ivp(
        lambda u, z: (model.perturbation(torch.from_numpy(z)) + model.unit).numpy(),
        (0, 0.7),
        x.numpy(),
        method="DOP853",
        rtol=5e-13,
        atol=2e-14,
    )
    assert sol.success
    target = torch.tensor(sol.y[:, -1]) - x - t * model.unit

    def error(steps):
        model.steps = steps
        return torch.linalg.norm(model.main(x, t) / SCALE - target).item()

    assert np.log2(error(32) / error(64)) > minimum
