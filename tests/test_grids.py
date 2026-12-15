import json
import pytest
import torch
from extension.flow import PathModel, cubic_step, event_bias, EXACT
from extension.paths import datasets, controls, observe, subdivide, SYSTEMS, GRIDS, evolve
from src.pilot import ROOT

torch.set_num_threads(1)
ARMS = json.loads((ROOT / "configs/grids.json").read_text())["arms"]


def test_cubic_integral_limit_and_derivatives():
    values = [
        torch.tensor(v, dtype=torch.float64, requires_grad=True)
        for v in (
            [0.2, -0.6, 0.35],
            [0.1, 0.4, 0.7],
            [-0.3, 0.0, 0.4],
            [0.8, 1.1, 1.4],
            [0.11, 0.7, 0.95],
        )
    ]
    h, c, a, b, dt = values
    final = cubic_step(*values)
    torch.testing.assert_close(cubic_step(h, c, a, b, 0 * dt), h, atol=1e-15, rtol=0)
    assert torch.autograd.gradcheck(cubic_step, tuple(values))
    err = h - c

    def f(e):
        return a * e - b * e**3

    step = dt / 160
    for _ in range(160):
        p = f(err)
        q = f(err + step * p / 2)
        r = f(err + step * q / 2)
        err = err + step * (p + 2 * q + 2 * r + f(err + step * r)) / 6
    torch.testing.assert_close(final, c + err, atol=1e-9, rtol=0)
    torch.testing.assert_close(
        torch.autograd.grad(final.sum(), values),
        torch.autograd.grad((c + err).sum(), values),
        atol=1e-8,
        rtol=0,
    )


def test_causal_event_mask():
    x = torch.tensor([[[0.0], [1.0], [1.0], [0.0], [0.0]]])
    mask = event_bias(x, torch.ones(1, 1, 1))[0, 0]
    torch.testing.assert_close(
        mask.isfinite(),
        torch.tensor(
            [[1, 0, 0, 0, 0], [1, 1, 0, 0, 0], [1, 1, 0, 0, 0], [1, 1, 0, 1, 0], [1, 1, 0, 1, 0]],
            dtype=torch.bool,
        ),
    )
    torch.testing.assert_close(mask[-1, [0, 1, 3]], torch.tensor([-2.0, -1.0, 0.0]))


@pytest.mark.parametrize("arm", ARMS)
def test_models_and_split_invariance(arm):
    torch.manual_seed(29)
    m = PathModel(arm, 32).double()
    assert abs(sum(p.numel() for p in m.parameters()) / 21500 - 1) < 0.05
    x = controls(4, 7, 3, 9)
    pred = m(x)
    assert pred.shape == (4, 7, 1)
    torch.testing.assert_close(m(x[:1, :3]), pred[:1, :3])
    pred.square().mean().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters())
    if m.view != "token" and m.kind in EXACT:
        fine = m(subdivide(x, 5))
        torch.testing.assert_close(pred, fine[:, 4::5], rtol=0, atol=2e-13)
        # An unequal subdivision with a zero-duration repeat tests identity at zero.
        alt = subdivide(x, 3)
        alt[:, :, 2] *= torch.tensor([0.0, 0.75, 2.25], dtype=torch.float64).repeat(7)
        torch.testing.assert_close(pred, m(alt)[:, 2::3], rtol=0, atol=2e-13)


@pytest.mark.parametrize("task", SYSTEMS)
def test_oracles_and_common_endpoints(task):
    data = datasets(task, 4, 6, 20)
    for name, _, factor, folds in GRIDS:
        x, y = data[name]
        fine, z = data[name + "_fine"]
        torch.testing.assert_close(fine, subdivide(x, folds))
        assert torch.equal(y, z[:, folds - 1 :: folds])
        assert (x[..., 2] >= 0.18 * factor).all() and (x[..., 2] <= 0.3 * factor).all()
        ref = observe(task, x.double(), pieces=factor, substeps=12)
        torch.testing.assert_close(ref, y.double(), atol=2e-6, rtol=1e-6)


def test_oscillator_against_augmented_exponential():
    for m in (0.0, 1.0):
        w = 1.8 + 2.4 * m
        A = torch.tensor([[0, 1, 0], [-w * w, -0.44 * w, w * w], [0, 0, 0]], dtype=torch.float64)
        v = torch.tensor([0.25, -0.3, 0.68], dtype=A.dtype)
        dt = 2.31
        ref = (torch.matrix_exp(A * dt) @ v)[:2]
        out = evolve("oscillator", v[:2], torch.tensor([0.68, m, dt], dtype=A.dtype))
        torch.testing.assert_close(ref, torch.stack(out), atol=1e-13, rtol=0)
