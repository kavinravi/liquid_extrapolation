import math

import numpy as np
import pytest
import torch
from scipy.integrate import solve_ivp

from charted import OrbitModel
from filon import Filon, Residual, weights
from orbits import SCALE
from torus import Task, analytic, system


def task():
    return Task("torus_shear_unit", "paths", 5, 4, "short", "rmse")


def test_filon_moments_and_gradient():
    z = np.array([[0.0, 1e-12, 0.4, -0.4, 0.985, 1.0, 1.9, 2.2, math.tau, -7.0, 41.0, -90.0]])
    w = torch.tensor(z, requires_grad=True)
    vals = weights(w)
    x, v = np.polynomial.legendre.leggauss(128)
    for i, s in enumerate([0.5, 1.0]):
        u = (x + 1) * s / 2
        phase = np.exp(1j * z.T * u)
        for value, f in zip(vals, [np.ones_like(u), 4 * u - 4 * u**2, 2 * u**2 - u], strict=True):
            q = value[:, i]
            guess = (phase @ (v * f)) * s / 2
            np.testing.assert_allclose(q.detach()[0], guess, rtol=0, atol=6e-12)
            grad = (1j * phase @ (v * u * f)) * s / 2
            both = [
                torch.autograd.grad(part.sum(), w, retain_graph=True)[0]
                for part in (q.real, q.imag)
            ]
            np.testing.assert_allclose(torch.complex(*both)[0], grad, rtol=0, atol=2e-10)


@pytest.mark.parametrize("rule", ["residual", 2, 3, 4])
def test_exact_shear(rule):
    model = (
        Residual(task(), 32, steps=1)
        if rule == "residual"
        else Filon(task(), 32, steps=1, rounds=rule)
    ).double()
    law = system(45991, "shear", "oblique")
    _, c, d, phase, w = law
    with torch.no_grad():
        model.offset.copy_(torch.tensor([c - 1, d], dtype=torch.float64))
        for j, a in enumerate((0.18, 0.115, 0.08, 0.055), 1):
            angle = math.tau * phase[j - 1, 0]
            model.raw[(model.k == torch.tensor([j, 0])).all(1), :, 1] = (
                torch.tensor([math.sin(angle), math.cos(angle)], dtype=torch.double)
                * a
                * w[j - 1]
                * j
            )
    rng = np.random.default_rng(45992)
    z = rng.random((32, 2))
    t = rng.random(32) * 3
    target = analytic(z, t, law)
    out = model.main(torch.tensor(z), torch.tensor(t[:, None])) / SCALE
    np.testing.assert_allclose(out.detach(), target, atol=3e-13, rtol=1e-13)
    out.square().mean().backward()
    assert all(p.grad.isfinite().all() for p in model.parameters())


@pytest.mark.parametrize("rule", ["residual", 2, 3, 4])
@torch.no_grad()
def test_local_convergence(rule):
    base = OrbitModel(task(), 32, frame="fourier", steps=1).double()
    model = (
        Residual(task(), 32, steps=1)
        if rule == "residual"
        else Filon(task(), 32, steps=1, rounds=rule)
    ).double()
    g = torch.Generator().manual_seed(45992)
    for p in base.parameters():
        p.normal_(std=0.04, generator=g)
    model.load_state_dict(base.state_dict())
    x = torch.rand((64, 2), generator=g, dtype=torch.double)

    def rhs(t, z):
        return (base.perturbation(torch.from_numpy(z.reshape(-1, 2))) + base.unit).numpy().ravel()

    sol = solve_ivp(
        rhs,
        (0, 0.05),
        x.numpy().ravel(),
        method="DOP853",
        t_eval=[0.01, 0.02],
        rtol=2e-13,
        atol=2e-14,
    )
    assert sol.success
    errors = []
    for h, y in zip(sol.t, sol.y.T, strict=True):
        out = model.main(x, x.new_full((len(x), 1), h)) / SCALE
        target = torch.from_numpy(y.reshape(-1, 2)) - x - h * base.unit
        errors.append(torch.linalg.norm(target - out).item())
    p = 4 if rule == "residual" else rule
    assert np.log2(errors[1] / errors[0]) > p + 0.8


@pytest.mark.parametrize("drift", ["zero", "unit", "mean"])
def test_differentiable_at_initialization(drift):
    model = Filon(task(), 32, steps=2, rounds=4, drift=drift)
    x = torch.rand((32, 8, 5))
    x[0, :, -1] = 1
    x[1, :, -1] = 0
    output = model(x)
    assert output.abs().max() == 0
    output.sum().backward()
    assert all(p.grad.isfinite().all() for p in model.parameters())
    assert model.raw.grad.abs().max() > 0
