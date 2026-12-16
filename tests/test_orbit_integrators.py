import numpy as np
import pytest
import torch
from scipy.integrate import solve_ivp

from charted import OrbitModel
from orbits import SCALE, OrbitTask


def create(frame, steps=4, band=4):
    return OrbitModel(
        OrbitTask("dummy", "paths", 5, 4, "short", "rmse"), 32, frame=frame, steps=steps, band=band
    ).double()


def pair():
    a, b = create("physical"), create("learned")
    gen = torch.Generator().manual_seed(43996)
    with torch.no_grad():
        for p in a.parameters():
            p.normal_(std=0.014, generator=gen)
        b.load_state_dict(a.state_dict(), strict=True)
    return a, b


def test_identical_derivatives():
    physical, learned = pair()
    rng = np.random.default_rng(43996)
    x = torch.tensor(rng.random((12, 2)))

    def chart(z):
        _, u, v = learned.coords(z)
        return torch.cat((u, v), -1)

    point, velocity = torch.autograd.functional.jvp(
        chart, x, physical.unit + physical.perturbation(x)
    )
    torch.testing.assert_close(
        velocity, learned.unit + learned.perturbation(point), rtol=1e-11, atol=1e-12
    )
    for model in (physical, learned):
        t = torch.zeros((12, 1), dtype=torch.double)
        _, rate = torch.autograd.functional.jvp(lambda s: model.main(x, s), t, torch.ones_like(t))
        torch.testing.assert_close(rate / SCALE, physical.perturbation(x), rtol=1e-11, atol=1e-12)


@torch.no_grad()
def test_both_frames_agree_under_accurate_integration():
    physical, learned = pair()
    x = torch.tensor([0.31, 0.79], dtype=torch.double)

    def endpoint(model, z):
        def rhs(t, y):
            return (model.unit + model.perturbation(torch.tensor(y))).numpy()

        solution = solve_ivp(rhs, (0, 1.4), z.numpy(), method="DOP853", rtol=2e-12, atol=2e-13)
        assert solution.success
        return torch.tensor(solution.y[:, -1])

    y, u, v = learned.coords(x)
    z = torch.cat((u, v), -1)
    target = endpoint(physical, x)
    pulled = x + learned.undo(x, y, u, endpoint(learned, z) - z)
    torch.testing.assert_close(pulled, target, rtol=1e-10, atol=1e-11)


@pytest.mark.parametrize("frame", ["learned", "physical", "fourier", "average"])
def test_initial_update_and_gradient(frame):
    model = create(frame)
    z = torch.rand((8, 3, 5), dtype=torch.double)
    torch.testing.assert_close(model(z), torch.zeros_like(z[..., :4]))
    model(z).sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.raw.grad.abs().max() > 0


@pytest.mark.parametrize("steps", [1, 2, 4])
def test_averaged_shear_and_resonance(steps):
    model = create("average", steps)
    base = create("fourier", steps)
    with torch.no_grad():
        model.raw[(model.k == torch.tensor([float(steps), 0])).all(1), 0, 1] = steps
        base.load_state_dict(model.state_dict())
        x = torch.tensor([[0.013, 0.25], [0.075, 0.15], [0.12, 0.25]], dtype=torch.double)
        h = torch.tensor([[1.0], [0.71], [0.02]], dtype=torch.double)
        p = steps * 2 * np.pi
        exact = (torch.sin(p * (x[:, 0] + h[:, 0])) - torch.sin(p * x[:, 0])) / p
        torch.testing.assert_close(model.main(x, h)[:, 1] / SCALE, exact, atol=1e-13, rtol=1e-12)
        assert abs(base.main(x, h)[0, 1] / SCALE) > 0.9
