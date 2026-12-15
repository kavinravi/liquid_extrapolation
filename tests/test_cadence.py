import numpy as np
import pytest
import torch
from scipy.integrate import solve_ivp

from cadence import H, hinge, installed, model, riccati, signal
from harness import TASKS
from harness.tasks import validate_bank
from pulses.systems import LAWS, truth
from scripts.duration_embedding import shift


@pytest.mark.parametrize("cell", [hinge, riccati])
def test_solution_and_sensitivity(cell):
    g = torch.Generator().manual_seed(112)
    m, a, b = torch.rand(3, 1, 9, 4, generator=g, dtype=torch.double)
    m = 2 * m - 1
    a, b = 0.1 + 11 * a, 0.1 + 11 * b
    a[0, 0], b[0, 0] = 0.1, 12
    m[0, 0] = torch.tensor([-1.0, -0.7, 0.0, 1.0])
    b[:, -1] = a[:, -1]
    t = torch.tensor([1 / 32, 1e-7, 0.9, 0.5, 0.1, 0.3, 1, 5, 0.18], dtype=torch.double).view(
        1, -1, 1
    )
    inputs = (m, a, b, t)
    h, y = cell(*inputs)
    z = np.zeros(4)
    for j, (center, left, right, dt) in enumerate(
        zip(*(v[0].numpy() for v in inputs), strict=True)
    ):

        def field(_, x):
            e = x[:4] - center
            if cell is hinge:
                v = np.clip(e, -0.4, 0.4)
                dz = -left * v - right * (e - v)
            else:
                dz = -e * ((1 - x[:4]) * left + (1 + x[:4]) * right) / 2
            return np.r_[dt * dz, x[:4]]

        sol = solve_ivp(
            field,
            (0, 1),
            np.r_[z, np.zeros(4)],
            method="DOP853",
            rtol=3e-13,
            atol=2e-15,
            max_step=0.02,
        )
        assert sol.success
        z, area = sol.y[:, -1].reshape(2, 4)
        np.testing.assert_allclose(y[0, j], area, atol=1e-10, rtol=0)
    np.testing.assert_allclose(h[0], z, atol=1e-10, rtol=0)
    v = tuple(q.repeat_interleave(3, 1) for q in inputs)
    last, means = cell(*v[:3], v[3] / 3)
    torch.testing.assert_close(last, h, atol=2e-14, rtol=0)
    torch.testing.assert_close(means.unflatten(1, (9, 3)).mean(2), y, atol=2e-14, rtol=0)
    last, means = cell(*v[:3], v[3] * 0)
    assert last.abs().max() == 0 and means.abs().max() == 0
    inputs = (*(q.requires_grad_() for q in inputs[:3]), (0.02 + t).requires_grad_())
    assert torch.autograd.gradcheck(cell, inputs, fast_mode=True)


def test_grid_and_time_changes():
    with installed():
        sample = None
        for key, task in TASKS.items():
            b = task.batches(879, 4, 13, case_seed=875)
            validate_bank(task, b)
            if sample is None:
                sample = b
            for split, (x, y) in b.items():
                assert torch.equal(x, sample[split][0])
                assert (y.abs() < 0.6).all()
            x, y = b["id"]
            assert x[..., -1].min() > H * 0.75 and x[..., -1].max() < H * 1.25
            assert torch.equal(x, b["long"][0][:, :24])
            assert torch.equal(b["fast"][0][..., 0], b["slow"][0][..., 0])
            torch.testing.assert_close(
                b["held"][1].view(4, 24, 4).mean(-1), y[..., 0], atol=1e-7, rtol=0
            )
            law = key.removeprefix("cadence_")
            if law in LAWS:
                for row in b["train"][0][:2]:
                    inputs = np.ones((1, 24, 3))
                    inputs[..., ::2] = row
                    np.testing.assert_allclose(
                        signal(inputs, law), truth(inputs, law) - 1, atol=2e-12, rtol=0
                    )


def test_equal_initialization_and_constant_trunk():
    with installed():
        task = TASKS["cadence_cubic"]
        x = task.batches(234, 3)["id"][0]
        for view in ("local", "fixed"):
            init = None
            for name in ("diag", "pair", "feedback", "riccati", "hinge"):
                torch.manual_seed(11)
                net = model(task, 12, kind=f"{view}_{name}")
                weights = torch.nn.utils.parameters_to_vector(net.parameters())
                if init is None:
                    init = weights
                assert torch.equal(init, weights)
                y = net(x)
                if view == "fixed":
                    other = model(task, 12, kind="hybrid_" + name)
                    other.load_state_dict(net.state_dict())
                    with other.embed.register_forward_pre_hook(shift(0)):
                        assert torch.equal(y, other(x))
                else:
                    split = x.repeat_interleave(4, 1)
                    split[..., -1] /= 4
                    joined = net(split).unflatten(1, (24, 4)).mean(2)
                    torch.testing.assert_close(y, joined, rtol=0, atol=1e-6)
