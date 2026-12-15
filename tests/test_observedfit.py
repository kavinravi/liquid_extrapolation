import numpy as np
import pytest
import torch

from harness import TASKS, runner
from harness.evaluation import evaluate, output
from observedfit import Sensor, coefficients, prediction, recover, scan, transition
from observedfit.__main__ import installed
from pulses.systems import truth
from study.run import token_loss


def sample(length=19):
    rng = torch.Generator().manual_seed(137)
    m, a, b, dt = torch.rand(4, 5, length, 1, dtype=torch.double, generator=rng)
    return (
        2 * m - 1,
        0.1 + 12 * a,
        0.05 + 12 * b,
        torch.tensor(0.53, dtype=torch.double),
        0.04 + dt / 3,
    )


@pytest.mark.parametrize("law", ["abs", "cubic", "diag"])
def test_mean_to_endpoint(law):
    m, a, b, _, t = sample()
    if law == "diag":
        b.zero_()
    m[0, 0] = t[0, 1] = 0
    t[1, 0], t[1, 1] = 1e-10, 10
    m.requires_grad_()
    coeff = coefficients(a, b, t)
    end, avg, jac = transition(m, coeff, law)
    (actual,) = torch.autograd.grad(end.sum(), m, retain_graph=True)
    torch.testing.assert_close(actual, jac, atol=1e-14, rtol=1e-13)
    recon = recover(avg, coeff, law)
    torch.testing.assert_close(recon, end, rtol=1e-13, atol=1e-14)
    (deriv,) = torch.autograd.grad(recon.sum(), m)
    torch.testing.assert_close(deriv, jac, rtol=1e-13, atol=1e-14)
    q = (100 * m.detach()).requires_grad_()
    gradient = torch.autograd.grad(recover(q, coeff, law).sum(), q)[0]
    assert (gradient >= -1e-14).all() and (gradient <= coeff[2] / coeff[4] + 1e-13).all()
    split1, obs1, _ = transition(m, coefficients(a, b, t / 3), law)
    split2, obs2, _ = transition(split1, coefficients(a, b, 2 * t / 3), law)
    torch.testing.assert_close(split2, end, atol=2e-14, rtol=0)
    torch.testing.assert_close((obs1 + 2 * obs2) / 3, avg, atol=2e-14, rtol=0)


@pytest.mark.parametrize("law", ["abs", "cubic", "diag"])
def test_gradient_and_rollout(law):
    m, a, b, c, t = sample()
    physical = torch.cat((m, torch.ones_like(t), t), -1).numpy()
    y = prediction(
        m, torch.ones_like(a) * 2, torch.ones_like(b) * (0 if law == "diag" else 6), 0.6, t, law
    )
    ref = truth(physical, "linear" if law == "diag" else law) - 1
    np.testing.assert_allclose(y[..., 0].numpy(), ref, rtol=0, atol=1e-14)
    if law == "diag":
        b.zero_()
    params = tuple(q.requires_grad_() for q in (m, a, b, c, t))
    exact = prediction(*params, law)
    perturb = torch.sin(torch.arange(m.numel()).reshape(m.shape).double())

    def value(target):
        p = prediction(*params, law, target, True)
        (g,) = torch.autograd.grad(((p - target) ** 2).mean(), m)
        (u,) = torch.autograd.grad(((exact - target) ** 2).mean(), m, retain_graph=True)
        return (p - exact).norm().item(), (u - g).norm().item()

    errors = [value(exact.detach() + n * perturb) for n in (1e-3, 1e-4, 1e-5)]
    if law == "diag":
        assert max(max(v) for v in errors) < 1e-14
    else:
        for before, after in zip(errors, errors[1:]):
            assert all(y > 0 and 60 < x / y < 140 for x, y in zip(before, after))
    y = exact.detach() + 0.008 * perturb
    for objective in (None, False, True):

        def forward(*params):
            return prediction(*params, law, None if objective is None else y, objective)

        assert torch.autograd.gradcheck(forward, params, fast_mode=True)


def test_parallel_prefix():
    a, b, *_ = sample(127)
    a.requires_grad_()
    expected = [b[:, 0]]
    for j in range(1, b.shape[1]):
        expected.append(expected[-1] * a[:, j] + b[:, j])
    expect = torch.stack(expected, 1)
    seen = scan(a, b)
    torch.testing.assert_close(expect, seen)
    torch.testing.assert_close(
        torch.autograd.grad(expect.sum(), a)[0], torch.autograd.grad(seen.sum(), a)[0]
    )


@pytest.mark.parametrize("view", ["constant", "point", "event"])
@pytest.mark.parametrize("obj", ["pair", "scan", "roll"])
def test_training_adapter_and_label_free_evaluation(view, obj, monkeypatch):
    with installed():
        task = TASKS["exposure_abs"]
        bank = task.batches(568, 4, 7)
        x, y = bank["train"]
        model = Sensor(task, 16, view=view, objective=obj, law="abs")
        true_loss = token_loss(model.supervised(x, y), y)
        measured = runner.token_loss(runner.output(model, x, task), y)
        torch.testing.assert_close(true_loss, measured)
        measured.mean().backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
        y2 = y.clone()
        y2[0, 10:] += 0.2
        a, b = (model.supervised(x, t) for t in (y, y2))
        assert torch.equal(a[1:], b[1:]) and torch.equal(a[:, :11], b[:, :11])
        assert torch.equal(a, b) == (obj == "roll")
        model.eval()
        with pytest.raises(RuntimeError):
            model.supervised(x, y)

        def forbidden(*args):
            pytest.fail("Labels reached the model at evaluation")

        monkeypatch.setattr(model, "supervised", forbidden)
        result = evaluate(model, task, bank=bank, batch_size=64)
        np.testing.assert_allclose(
            result.predictions["id"], model(bank["id"][0]).detach().numpy(), atol=1e-6
        )
    assert runner.output is output and runner.token_loss is token_loss


@pytest.mark.parametrize("law", ["abs", "cubic", "diag"])
def test_residual_bounds_and_sharp_linear_example(law):
    m, a, b, c, t = sample(131)
    if law == "diag":
        a.fill_(2.0)
        b.zero_()
        t.fill_(0.125)
    else:
        a = a.clamp_min(1.5)
        t = t.clamp_min(0.1)
    y = prediction(m, a, b, c, t, law)
    noise = 0.05 * torch.sin(19 * m)
    if law == "diag":
        noise[0] = 0.05
        noise[1, ::2] = 0.05
        noise[1, 1::2] = -0.05
    target = y + noise
    f = y - target
    p = prediction(m, a, b, c, t, law, target) - target
    n = prediction(m, a, b, c, t, law, target, True) - target
    rate = (a * t).min()
    r = (-rate).exp()
    d = (1 - r) / rate
    # Bounds on the state Hessian over the line from the closed-form endpoint maps.
    k = (2 if law == "abs" else 3) * ((b / a) if law == "abs" else (b / a).sqrt()).max()
    for order in [1, 2, 4, torch.inf]:

        def norm(v, q=order):
            return v.abs().max() if q == torch.inf else v.abs().pow(q).mean().pow(1 / q)

        # The alternating affine example attains the upper bound in the infinity norm.
        assert (1 - r) * norm(f) - 1e-15 <= norm(p) <= (1 + r) * norm(f) + 1e-15
        assert (1 - r) * norm(p) - 1e-15 <= norm(n) <= norm(p) / (1 - r) + 1e-15
        assert norm(n - f) <= k * r * r * norm(f, 2 * order) ** 2 / (2 * d * c * (1 - r)) + 2e-15
    if law == "diag":
        torch.testing.assert_close(n, f, rtol=0, atol=1e-15)
        torch.testing.assert_close(p[:, 1:], f[:, 1:] - r * f[:, :-1], rtol=0, atol=1e-15)
        torch.testing.assert_close(
            (p[:2, 1:] / f[:2, 1:]).mean((1, 2)), torch.stack((1 - r, 1 + r))
        )
