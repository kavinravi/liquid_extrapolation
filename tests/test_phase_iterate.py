import numpy as np
import pytest
import torch

from interference.models import rollout
from phasecorrect.iterate import Propagation, linearization, output
from scripts.phase_variable import sample
from scripts.repair_boundary import trajectory, initial
import mpmath as mp


@pytest.mark.parametrize("size", [1.0e-10, 0.008, 0.45, 1.1])
@pytest.mark.parametrize("bit", [True, False])
def test_jacobian(size, bit):
    z = torch.tensor([0.8, -0.7, 0.2, 0.72, -0.5, 0.1], dtype=torch.double)
    z[0 if bit else 2 : 2 if bit else 4] *= size

    def evaluate(x):
        return linearization(
            torch.view_as_complex(x.reshape(3, 2)),
            torch.tensor(bit),
            torch.tensor(1.3, dtype=z.dtype),
            1.2,
            -0.43,
        )

    jac = torch.autograd.functional.jacobian(
        lambda a: torch.view_as_real(evaluate(a)[0]).flatten(), z
    )
    torch.testing.assert_close(jac, evaluate(z)[1], rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("n", [1, 2, 7, 10])
@pytest.mark.parametrize("method", ["direction", "repair", "newton", "projected"])
def test_prefix_causality_and_convergence(n, method):
    x, r = map(torch.from_numpy, sample(429, n, 0.075, "fixed"))
    x[0, :, 5] = 1
    solver = Propagation(x, r)

    def update(obj, state):
        if method in ("direction", "repair"):
            return obj.direction(state, repair=method == "repair")
        return obj.newton(state, normalize=method == "projected")

    a = solver.start
    y = rollout(x, r)
    switches = torch.nn.functional.pad(torch.cumsum(x[:, 1:, 3] != x[:, :-1, 3], 1), (1, 0))
    m = max(1, n - 2)
    alt = Propagation(x[:, :m], r[:, :m])
    z = alt.start
    for j in range(1, n + 1):
        a = update(solver, a)
        z = update(alt, z)
        torch.testing.assert_close(a[:, :m], z, atol=1e-10, rtol=0)
        ok = (
            switches < j
            if method in ("direction", "repair")
            else (torch.arange(n) < j).expand_as(switches)
        )
        torch.testing.assert_close(output(a)[ok], y[ok], atol=1e-10, rtol=0)
        if method != "newton":
            torch.testing.assert_close(
                a.abs().square().sum(-1), 2 * torch.ones_like(y), atol=1.0e-12, rtol=0
            )


def test_scans_against_complex_trajectory():
    x = torch.zeros((1, 14, 6), dtype=torch.double)
    x[0, 0, :2] = torch.tensor([0.15, 0.25], dtype=torch.double)
    x[0, 2::2, 3] = 1
    x[..., 4:] = 1
    x[:, :2, 5] = 2 * np.arccos(0.075) / np.pi
    r = torch.zeros((1, 14, 3), dtype=x.dtype)
    r[..., 0] = 0.5
    prop = Propagation(x, r)
    with mp.workdps(68):
        for repair in (True, False):
            a = prop.start
            y = initial(mp.pi * 0.075, 0.075, 12)
            for _ in range(4):
                y, _ = trajectory(mp.pi * 0.075, 0.075, 12, y, repair)
                a = prop.direction(a, repair)
                np.testing.assert_allclose(
                    np.array(y, complex)[1:, :3], a.numpy()[0], atol=1e-12, rtol=0
                )


@pytest.mark.parametrize("method", ["repair", "newton"])
def test_rate_gradients(method):
    x, r = map(torch.from_numpy, sample(562, 6, 0.11, "fixed"))
    r.requires_grad_()

    def evaluate(v):
        p = Propagation(x, v)
        a = p.start
        for _ in range(2):
            a = p.direction(a, True) if method == "repair" else p.newton(a)
        return output(a)[:, -1].sum()

    g = torch.autograd.grad(evaluate(r), r)[0]
    d = torch.sin(r.detach() + 0.43)
    eps = 1e-5
    diff = (evaluate(r + eps * d) - evaluate(r - eps * d)) / (2 * eps)
    torch.testing.assert_close((g * d).sum(), diff, atol=1e-8, rtol=1e-7)
