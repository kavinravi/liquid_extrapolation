import pytest
import torch

from correction import Probe, iterate
from exposure import installed
from harness import TASKS
from observedfit import coefficients, prediction, rollout


@pytest.mark.parametrize("law", ["cubic", "abs", "diag"])
@pytest.mark.parametrize("init", ["zero", "mean"])
def test_bounds_and_derivatives(law, init):
    rng = torch.Generator().manual_seed(2371)
    m, a, b, dt, y = torch.rand(5, 6, 39, 1, generator=rng, dtype=torch.double)
    m = m * 2 - 1
    a = 0.1 + 10 * a
    b = b * 0 if law == "diag" else 0.1 + 10 * b
    dt = dt**2
    dt[0, ::5] = 0
    gain = 0.63
    physical = (m, a, b, gain, dt, law)
    target = y - 0.5 if init == "mean" else None
    h0 = rollout(m, coefficients(a, b, dt), law)
    p = prediction(*physical)
    for steps in [1, 2, 3, 5, 39]:
        v, h, error, upper = iterate(*physical, steps=steps, target=target, bound=True)
        if target is not None and steps == 1:
            assert torch.equal(v, prediction(*physical, target=target, correction=True))
        assert ((h - h0).abs() <= error + 1e-14).all()
        assert ((v - p).abs() <= upper + 1e-14).all()
        if steps == 39 or law == "diag":
            torch.testing.assert_close(p, v, atol=2e-14, rtol=0)
    m = m[:2, :8].requires_grad_()

    def response(z):
        return iterate(
            z,
            a[:2, :8],
            b[:2, :8],
            gain,
            dt[:2, :8],
            law,
            steps=3,
            target=target[:2, :8] if init == "mean" else None,
        )

    assert torch.autograd.gradcheck(response, (m,), fast_mode=True)
    with pytest.raises(ValueError):
        iterate(*physical, steps=0)


def test_label_free_start_and_probe():
    with installed():
        task = TASKS["exposure_cubic"]
        x, y = task.batches(1, 4, 4)["train"]
        model = Probe(task, 16, view="event", law="cubic", objective="roll")
        base = model(x)
        assert torch.equal(base, model.supervised(x, y))
        model.objective = "mean_2"
        p = model.supervised(x, y)
        y2 = y.clone()
        y2[:, 8:] += 1
        assert torch.equal(p[:, :9], model.supervised(x, y2)[:, :9])
        model.objective = "zero_3"
        assert torch.equal(model.supervised(x, y), model.supervised(x, y2))
        model.eval()
        with pytest.raises(RuntimeError):
            model.supervised(x, y)
        torch.testing.assert_close(model(x), base)
