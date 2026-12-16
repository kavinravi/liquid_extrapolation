import math

import numpy as np
import pytest
import torch
from scipy.integrate import quad, solve_ivp
from scipy.special import expit

from basisfit import Basis
from contexts import installed
from dwell import Interval, clock_bias, response
from harness import TASKS, evaluation


def test_clock_matches_integrals_with_arbitrary_logits_and_changing_rates():
    dt = np.array([0, 0.01, 1.0, 0.7, 5.0])
    a = np.array([0, 0.5, 1.1, 2.0, 0.003])
    end = dt.cumsum()
    value = np.array([0.7, -1.2, 1.9, 0.7, -0.8])
    logits = np.random.default_rng(12).standard_normal((5, 5))
    x = torch.from_numpy(a * dt)[None, None]
    bias = clock_bias(x, x.new_ones(5, 5).triu(), mass=True, origin=True)[0, 0]
    torch.testing.assert_close(bias.exp().sum(-1), x.new_ones(5))
    prediction = (bias + torch.from_numpy(logits)).softmax(-1) @ torch.from_numpy(value)
    for i in range(5):
        weights = []
        for j in range(i + 1):
            later = a[j + 1 : i + 1] @ dt[j + 1 : i + 1]
            mass = (
                quad(
                    lambda t: a[j] * math.exp(a[j] * (t - end[j])), end[j - 1], end[j]
                )[0]
                if j
                else 1
            )
            weights.append(mass * math.exp(logits[i, j] - later))
        assert prediction[i].item() == pytest.approx(
            np.average(value[: i + 1], weights=weights), abs=1e-12, rel=1e-12
        )


@pytest.mark.parametrize("kind", ["warp", "lag"])
def test_continuous_cell_against_independent_integration(kind):
    p = np.random.default_rng(17).normal(size=(7, 4)) * 2
    p[3, 1] = p[3, 0]
    durations = [0.0, 0.01, 1.2, 1.3, 0.8, 1.0, 5.0]
    y = [0.0, 0.0]
    truth = []
    for (r, s, v, c), t in zip(p, durations, strict=True):
        a, b = np.logaddexp(0, [r, s])
        u = np.tanh(v)
        mix = expit(c)
        k = 0.9 * np.tanh(s)

        def rhs(_, state):
            h, g = state
            if kind == "lag":
                return [a * (u - h), b * (u + mix * (h - u) - g)]
            target = u * mix
            return [0.0, a * (1 + k * (g + target) / 2) / (1 + k * g) * (target - g)]

        y = solve_ivp(rhs, (0, t), y, method="DOP853", atol=1e-13, rtol=1e-12).y[:, -1]
        truth.append(y[1])
    params = torch.tensor(p[None], requires_grad=True)
    times = params.new_tensor(durations)[None, :, None]
    got = response(params, times, kind)
    np.testing.assert_allclose(
        got.detach().numpy().ravel(), truth, atol=2e-12, rtol=2e-12
    )
    assert torch.autograd.gradcheck(lambda w: response(w, times, kind), (params,))


def test_exact_original_and_rest_information():
    with installed():
        task = TASKS["context_exchange"]
        torch.manual_seed(77)
        baseline = Basis(task, 16, spec="swiglu").double()
        torch.manual_seed(77)
        same = Interval(
            task, 16, timing="index", origin=False, local=False, content="dt"
        ).double()
        commands = task.batches(118, 8)["longer"][0][..., -3:].double()
        torch.testing.assert_close(
            baseline.features(commands), same.features(commands), atol=1e-13, rtol=1e-12
        )
        a, b = commands[:, :1], commands[:, :1].clone()
        b[..., 2] *= 3
        for origin in (True, False):
            net = Interval(task, 16, origin=origin).double()
            diff = (net.features(a) - net.features(b)).abs().max()
            if origin:
                assert diff > 0.001
            else:
                assert diff < 1e-14


@pytest.mark.parametrize("cell", ["swiglu", "lag", "affine", "warp", "frozen", "end"])
def test_subdivision_with_recalibration_and_full_prompt_checks(cell):
    with installed():
        task = TASKS["context_valve"]
        data = task.batches(73, 8, 10)
        x, y = data["train"]
        torch.manual_seed(919)
        net = Interval(task, 16, rates="command", cell=cell, both=True)
        with torch.no_grad():
            net.modulate.weight.normal_()
        ref = Basis(task, 16, spec="swiglu")
        assert (
            sum(w.numel() for w in net.parameters())
            == sum(w.numel() for w in ref.parameters()) + 12
        )
        evaluation.check_training(net, task, x)
        evaluation.check_model(net, task, data["uneven"][0])
        (net(x) - y).square().mean().backward()
        assert all(
            w.grad is not None and w.grad.isfinite().all() for w in net.parameters()
        )
        net.double()
        base = data["longer"][0].double()
        split = base.repeat_interleave(3, 1)
        split[:, 1:, :-3] = 0
        split[..., -1] *= split.new_tensor([0.125, 0.125, 0.75]).repeat(base.shape[1])
        diff = (net(base) - net(split)[:, 2::3]).abs().max()
        if cell in ("frozen", "end"):
            assert diff > 1e-5
        else:
            assert diff < 2e-12


@pytest.mark.parametrize("kind", ["lag", "warp", "affine", "frozen", "end"])
def test_duration_boundaries(kind):
    gen = torch.Generator().manual_seed(812)
    p = torch.randn(8, 48, 32, generator=gen) * 12
    p.requires_grad_(True)
    dt = torch.tensor([0.0, 1e-8, 0.1, 2.0, 1e4, 0.0]).repeat(8, 8).unsqueeze(-1)
    y = response(p, dt, kind)
    assert y.abs().max() < 1.00002
    torch.testing.assert_close(y[:, 5::6], y[:, 4::6], atol=2e-6, rtol=1e-6)
    y.sum().backward()
    assert p.grad.isfinite().all()


def test_same_targets_and_real_endpoint_movement():
    import dwell
    from contexts import KINDS
    from harness.plan import assignment

    balanced = [0] * 4
    with installed():
        old = [TASKS["context_" + k].batches(75087, 12, 16) for k in KINDS]
    with dwell.installed():
        for name, expected in zip(dwell.NAMES, old, strict=True):
            for seed in range(75087, 75091):
                balanced[assignment(name, seed, 4)] += 1
            got = TASKS[name].batches(75087, 12, 16)
            for key in expected:
                for a, b in zip(got[key], expected[key], strict=True):
                    assert torch.equal(a, b)
            targets = {k: y.numpy() for k, (_, y) in got.items() if k != "train"}
            predictions = {k: y.copy() for k, y in targets.items()}
            predictions["equal"][:, ::2] += 10
            predictions["uneven"][:, 1::2] += 0.1
            scores = dwell.summary(predictions, targets)
            assert scores["equal"]["move_max"] < 2e-6
            assert scores["uneven"]["move_rms"] == pytest.approx(0.1, abs=2e-6)
    assert balanced == [4] * 4
