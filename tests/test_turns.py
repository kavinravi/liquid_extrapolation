import math
from itertools import product

import numpy as np
import pytest
import torch
from scipy.integrate import solve_ivp

import turns
from harness import check_model, get_task
from harness.tasks import validate_bank
from turns.models import Axis, Motion, Sequence


def test_design_matches_and_separates():
    seen = {}
    for order, schedule in product(turns.ORDERS, turns.SCHEDULES):
        x = turns.generate(105, order, schedule, "train", 192)
        assert x.shape == (192, 4, 5) and (x[:, 1:, :3] == 0).all()
        assert (x[:, :, 3].sum(1) == 2).all()
        t = x[:, :, 4].astype(float)
        assert ((t.mean(0) == 2) & (t.var(0) == 0.5) & (t.min(0) == 1) & (t.max(0) == 3)).all()
        if order == "hidden":
            seen[schedule] = x
        else:
            np.testing.assert_array_equal(x, seen[schedule][:, [0, 2, 1, 3]])
        for family in turns.FAMILIES:
            y = [turns.simulate(x, turns.system(105, family, w)) for w in turns.WORLDS]
            for i, j in product(range(4), repeat=2):
                expected = (order == "hidden" or i % 2 == j % 2) and (
                    schedule == "grid" or i // 2 == j // 2
                )
                assert np.array_equal(y[i], y[j]) == expected


def test_every_split_and_input_alignment():
    with turns.installed():
        task = get_task("turns_twist_p1_hidden_grid")
        bank = task.batches(72, 48, 96)
        validate_bank(task, bank)
        assert tuple(bank) == turns.SPLITS
        for k in ("short", "random", "gap", "chain", "fine"):
            assert np.array_equal(bank[k][0], turns.generate(72, "shown", "stagger", k, 48))
        for k in ("train", "id", "order", "repeat"):
            assert (bank[k][0][..., -1] >= 1).all()
        assert ((bank["short"][0][..., -1] > 0) & (bank["short"][0][..., -1] < 1)).all()
        torch.testing.assert_close(bank["short"][1], bank["fine"][1][:, 7::8], atol=3e-7, rtol=0)
        assert torch.equal(bank["clock"][0][:, [0, 2, 1, 3]], bank["short"][0])
        assert torch.equal(bank["id"][0][:, [0, 2, 1, 3]], bank["order"][0])


def integrate(start, token, law):
    a, b, c, d, e, s, k = law
    cmd, t = token[3:]

    def rhs(_, v):
        x, y, z = v
        rad = (d + e * x) ** 2
        u = s * (a + c * x)
        rate = b + math.tau * k
        return [-rate * y, rate * x, 0.0] if cmd else [0.0, -rad * y - u * z, u * y - rad * z]

    sol = solve_ivp(rhs, (0, float(t)), start, method="DOP853", rtol=3e-12, atol=3e-14)
    assert sol.success
    return sol.y[:, -1]


def test_truth_and_ideal_model_against_adaptive_solver():
    x = turns.generate(13, "shown", "stagger", "train", 24)
    with turns.installed():
        task = get_task("turns_rigid_p0_shown_grid")
        net = Motion(task, 36, "both").double()
    for family, world in product(turns.FAMILIES, turns.WORLDS):
        law = turns.system(13, family, world)
        a, b, c, d, e, sign, wind = law
        fields = dict(
            a=(a - 0.9) / 2,
            b=(b - 0.76) / 2,
            c=c / 2,
            d=(d - 0.24) / 2,
            e=e / 2,
            direction=sign * math.pi / 8,
            turn=(2 * wind - 1) * math.pi / 8,
        )
        with torch.no_grad():
            for k, v in fields.items():
                net.par[k].fill_(v)
            y = turns.simulate(x, law)
            np.testing.assert_allclose(
                net(torch.tensor(x, dtype=torch.float64)), y, rtol=0, atol=2e-14
            )
        p = x[3, 0, :3][::-1].astype(float)
        for i, token in enumerate(x[3]):
            p = integrate(p, token, law)
            assert abs(p[0] - y[3, i, 0]) < 1e-10


def test_averaging_trajectories_is_not_averaging_updates():
    with turns.installed():
        task = get_task("turns_twist_p0_shown_grid")
        net = Motion(task, 36, "both").double()
        other = Motion(task, 36, "local").double()
    x = turns.generate(31, "shown", "grid", "chain", 72)
    ys = [turns.simulate(x, (0.9, 0.76, 0.0, 0.24, 0.0, s, k)) for s, k in product((-1, 1), (0, 1))]
    with torch.no_grad():
        t = torch.tensor(x, dtype=torch.float64)
        np.testing.assert_allclose(net(t), np.mean(ys, axis=0), atol=1e-14)
        assert (net(t) - other(t)).square().mean().sqrt() > 0.05


def test_hidden_gradient_and_integer_gradient_are_exact_zeros():
    for order, schedule in product(turns.ORDERS, turns.SCHEDULES):
        with turns.installed():
            task = get_task(f"turns_twist_m1_{order}_{schedule}")
            net = Motion(task, 36, "both")
            x, y = task.batches(953, 24, 48)["train"]
            (net(x) - y).square().mean().backward()
            for k, fixed in (("direction", order == "hidden"), ("turn", schedule == "grid")):
                assert (net.par[k].grad.item() == 0) == fixed


@pytest.mark.parametrize("mode", ["axis", "axis_static", "axis_rate", "axis_phase"])
def test_axis_semigroup_held_features(mode):
    gen = torch.Generator().manual_seed(92)
    net = Axis(36, mode).double()
    h = torch.randn(5, 12, 3, dtype=torch.double, generator=gen)
    p = torch.randn(5, 12, 10, dtype=torch.double, generator=gen)
    p[0, :, 3:6] = 0
    t = torch.rand(5, 1, 1, dtype=torch.double, generator=gen)
    step = net.step(h, p, t)
    assert torch.equal(net.step(h, p, t * 0.0), h)
    torch.testing.assert_close(
        net.step(step, p, 0.73 * t), net.step(h, p, 1.73 * t), rtol=2e-13, atol=3e-14
    )
    axis = p[..., 3:6]
    torch.testing.assert_close(
        ((step - h) * axis).sum(-1), torch.zeros_like(h[..., 0]), atol=5e-14, rtol=0
    )
    u, v = h[1:], p[1:]
    assert torch.autograd.gradcheck(
        lambda a, b: net.step(a, b, t[1:]), (u.requires_grad_(), v.requires_grad_()), fast_mode=True
    )
    test = net.step(h * 0.6, p, t) - (0.6 * step + 0.4 * net.step(h * 0, p, t))
    assert (test.abs().max().item() < 1e-12) == (mode == "axis_static")


def test_preflight_and_gradients():
    with turns.installed():
        task = get_task("turns_twist_m0_shown_stagger")
        x, y = task.batches(958, 24)["short"]
        for factory, kind in [
            (Motion, "both"),
            (Motion, "local"),
            (Sequence, "axis"),
            (Sequence, "standalone"),
        ]:
            net = factory(task, 36, kind)
            check_model(net, task, x)
            (net(x) - y).square().mean().backward()
            assert all(v.grad is not None and v.grad.isfinite().all() for v in net.parameters())
