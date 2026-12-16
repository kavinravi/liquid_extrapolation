import numpy as np
import pytest
import torch
from scipy.integrate import solve_ivp

import readouts as r
from harness import check_model, get_task
from harness.tasks import validate_bank
from readouts.models import CELLS, PHYSICAL, Motion, Sequence, Shear


def test_split_alignment_support_and_equivalence():
    with r.installed():
        banks = {}
        for law in r.LAWS:
            task = get_task("readouts_" + law)
            data = banks[law] = task.batches(513, 32, 64)
            validate_bank(task, data)
            assert tuple(data) == r.SPLITS
            assert torch.equal(data["train"][0], task.batches(513, 4, 64)["train"][0])
            for k, (x, y) in data.items():
                assert (x[:, 1:, :2] == 0).all()
                assert (x[:, :-1, 3] == 0).all() and (x[:, -1, 3] == 1).all()
                assert (y[:, :-1] == 0).all()
                if k in ("train", "id"):
                    assert (x[..., [2, 4]] == x[:, :1, [2, 4]]).all()
                    assert x[:, 0, 2].sum() == len(x) / 2
                if k in ("short", "early", "fine"):
                    assert (x[..., 4] < 0.25).all()
                else:
                    assert ((x[..., 4] >= 0.25) & (x[..., 4] <= 0.5)).all()
            changed = data["id"][0].clone()
            changed[:, 2:, 2] = 1 - changed[:, 2:, 2]
            assert torch.equal(changed, data["switch"][0])
            torch.testing.assert_close(
                data["mixed"][1][:, -1], data["fine"][1][:, -1], atol=2e-7, rtol=0
            )
        for suffix in ("full", "weak", "blind"):
            for k in r.SPLITS:
                x, y = banks[suffix + "p"][k]
                a, b = banks[suffix + "m"][k]
                assert torch.equal(x, a)
                same = k in ("train", "id", "short", "long") and suffix == "blind"
                assert torch.equal(y, b) == same
                if same:
                    assert not np.array_equal(
                        r.simulate(x.numpy(), r.system(513, "blindp"))[0],
                        r.simulate(a.numpy(), r.system(513, "blindm"))[0],
                    )


def test_simulator_and_ideal_learner_against_solver():
    x = r.generate(7, "mixed", 16)
    with r.installed():
        task = get_task("readouts_ripple")
        net = Motion(task, 32, "shear2").double()
    for law in r.LAWS:
        drift, shear, sensor = p = r.system(8, law)
        z, y = r.simulate(x, p)
        v = x[0, 0, :2].astype(float)
        for _, _, a, _, t in x[0]:
            j = int(a)

            def rhs(_, state):
                angle = r.TAU * state[j] * np.arange(1, 3)
                f = drift[j].copy()
                f[1 - j] += (np.column_stack([np.cos(angle), np.sin(angle)]) * shear[j]).sum()
                return f

            solution = solve_ivp(rhs, (0, float(t)), v, method="DOP853", rtol=3e-13, atol=3e-14)
            assert solution.success
            v = solution.y[:, -1]
        np.testing.assert_allclose(z[0], v, rtol=0, atol=5e-12)
        with torch.no_grad():
            net.speed.copy_(torch.from_numpy(drift) - net.base)
            net.coef.copy_(torch.from_numpy(shear))
            net.sensor.copy_(torch.from_numpy(sensor) / 2)
            data = torch.from_numpy(x).double()
            np.testing.assert_allclose(net.states(data)[:, -1], z, rtol=0, atol=5e-14)
            np.testing.assert_allclose(net(data)[:, -1, 0], y, rtol=0, atol=5e-14)


@pytest.mark.parametrize("mode", CELLS)
def test_subdivision_and_gradients(mode):
    gen = torch.Generator().manual_seed(357)
    net = Shear(32, mode).double()
    h = torch.randn(5, 16, 2, dtype=torch.double, generator=gen)
    p = torch.randn(5, 16, net.size, dtype=torch.double, generator=gen)
    p[0, :, 0] = 0
    p.requires_grad_()
    t = torch.rand(5, 1, dtype=torch.double, generator=gen)
    y = net.step(h, p, t)
    assert torch.equal(net.step(h, p, t * 0), h)
    twice = net.step(net.step(h, p, t / 3), p, t * 2 / 3)
    if mode in ("left", "translation"):
        assert (twice - y).abs().max() > 1e-3
    else:
        torch.testing.assert_close(twice, y, atol=1e-13, rtol=0)
    affine_defect = y + net.step(-h, p, t) - 2 * net.step(h * 0, p, t)
    assert (affine_defect.abs().max().item() < 1e-13) == (mode in ("translation", "tangent"))
    y.square().mean().backward()
    assert torch.isfinite(p.grad).all()
    assert (p.grad.abs().sum((0, 1)) > 0).all()


@pytest.mark.parametrize("kind", CELLS + PHYSICAL + ("standalone", "liquid", "swiglu"))
def test_unmasked_path_causality_and_mask(kind):
    with r.installed():
        task = get_task("readouts_cross")
        net = (Motion if kind in PHYSICAL else Sequence)(task, 32, kind)
        x = task.batches(142, 4)["chain"][0]
        with torch.no_grad():
            y = net.path(x)
            assert torch.equal(y * x[..., 3:4], net(x))
            altered = x.clone()
            altered[:, 9:, :] = x[:, 9:, :].roll(1, 0)
            altered[:, :, 3] = 1
            torch.testing.assert_close(net.path(altered)[:, :9], y[:, :9], rtol=0, atol=1e-6)
        check_model(net, task, x)
