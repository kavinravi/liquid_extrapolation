import numpy as np
import pytest
import torch

from delay import Integral, TASK, delayed, example, generate, installed
from harness.tasks import validate_bank
from scripts.delay_scores import TESTS, comparisons, references, scores


def test_response_from_circle():
    x, y = generate(8, 16, seed=423, jitter=True)
    profile = np.zeros((8, 128))
    for i, tokens in enumerate(x.transpose(0, 1)):
        for row, (u, b, dt) in enumerate(tokens.numpy()):
            n = int(128 * dt)
            profile[row] = np.roll(profile[row], -n)
            profile[row, -n:] = 0.5 * (profile[row, -n:] + u) if u else 0.5 * b * profile[row, -n:]
        np.testing.assert_array_equal(profile.mean(axis=1), y[:, i, 0].numpy())


def test_bank():
    with installed():
        first = TASK.batches(5, 12, 8, case_seed=120)
        again = TASK.batches(6, 12, 8, case_seed=120)
        validate_bank(TASK, first)
        net = Integral("linear", 16, "fixed").double()
        with torch.no_grad():
            net.rates.copy_(torch.tensor([0.5, -0.5, 0.25]))
            for name, (x, y) in first.items():
                assert torch.equal(again[name][0], x) == (name != "train")
                torch.testing.assert_close(net(x.double()), y.double(), rtol=0, atol=1e-14)
                assert (x[:, :, 2].sum(1) == 2).all()
            for name, sign in [("same", 1), ("opposite", -1)]:
                assert (first[name][1][:, -1] == 0.25 * sign).all()
            orig = first["id"][0].repeat_interleave(8, dim=1)
            orig[:, :, 2] /= 8
            assert torch.equal(orig, first["subdivide"][0])


def test_resolution():
    x = np.array([[1, -1], [-1, 1]])
    b = np.array([[1, -1], [1, -1]])
    duration = np.full_like(x, 8)
    inputs, y = example(x, b, duration, duration)
    np.testing.assert_array_equal(y[:, -1, 0].numpy(), [0.25, -0.25])
    with pytest.raises(ValueError):
        example(x, b, duration, duration + 1)
    v = torch.tensor(1.087, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda t: delayed(inputs.double(), t), v)


@pytest.mark.parametrize("kind", ["linear", "local", "liquid", "gru", "swiglu"])
def test_lag_causal(kind):
    torch.manual_seed(821)
    x = generate(7, 8, 432, jitter=True)[0].double()
    net = Integral(kind, 16, "learned").double()
    y = net(x)
    torch.testing.assert_close(net(x[:, :10]), y[:, :10])
    y.square().sum().backward()
    assert torch.isfinite(net.shift.grad)
    assert net.shift.grad != 0


def test_exact_and_block_means():
    x, y = generate(16, 8, 133, jitter=False)
    refs = dict(references(x.double().numpy()))
    truth = y.numpy()[..., 0]
    for key in ("exact", "bins8", "bins16", "bins32"):
        np.testing.assert_array_equal(refs[key], truth)
    assert scores(refs["bins4"], truth, "id")["terminal"] > 0
    x, y = generate(16, 8, 133, jitter=True)
    np.testing.assert_array_equal(dict(references(x.double().numpy()))["exact"], y[..., 0].numpy())
    xs, ys = generate(64, 1, 133, jitter=False)
    np.testing.assert_allclose(dict(references(xs.double().numpy()))["ode"], ys[..., 0].numpy())


def test_paired_decisions():
    seeds = list(range(12))
    vals = {
        (s, m, part): dict(
            terminal=0.1 if m.endswith("fixed") else 0.2, id_ok=True, zero=1.0, attempt=1
        )
        for s in seeds
        for m in set(sum(TESTS, ()))
        for part in ("id", "q16", "q32", "q64", "jitter64")
    }
    a, b = comparisons(vals, seeds)
    assert sum(r["passes"] for r in a) == 4 and len(b) == 108
    vals[5, "gru_fixed", "id"]["attempt"] = 2
    a, _ = comparisons(vals, seeds)
    assert [r["qualified"] for r in a] == [12, 11, 12, 12, 11, 12, 12, 12, 12]
    assert sum(r["passes"] for r in a) == 3 and a[1]["p"] == a[4]["p"] == 1
    vals[2, "local_zero", "id"]["terminal"] = 0.51
    vals[2, "gru_fixed", "jitter64"]["terminal"] = 2
    vals[4, "liquid_zero", "id"]["id_ok"] = False
    a, _ = comparisons(vals, seeds)
    assert sum(r["passes"] for r in a) == 1 and a[0]["passes"]
    with pytest.raises(ValueError):
        comparisons(vals, [0] * 12)
