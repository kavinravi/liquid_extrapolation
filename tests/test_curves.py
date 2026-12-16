import numpy as np
import pytest
import torch

import curves as c
from curves import models
from harness import TASKS
from harness.evaluation import check_model, check_training
from harness.tasks import validate_bank


@pytest.mark.parametrize("law", c.LAWS)
def test_independent_unit_fields_and_derivatives(law):
    sys = c.system(67, law)
    x = np.linspace(-6, 6, 302)
    assert sorted(sys.axes) == [0, 0, 1, 1]
    for j, h in enumerate(sys.orders):
        seams = 2 * np.pi * np.arange(h) / h - sys.angles[j]
        a = np.r_[x, seams]
        k = np.full(len(a), j)
        f, d = sys.field(k, a), sys.field(k, a, True)
        for v in (f, d):
            np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1, atol=3e-15)
        np.testing.assert_allclose((f * d).sum(-1), 0, atol=3e-15)
        np.testing.assert_allclose(f, sys.field(k, a + 2 * np.pi), atol=8e-15)
        np.testing.assert_allclose(d, sys.field(k, a + 2 * np.pi, True), atol=3e-14)
        delta = 1.0e-7
        finite = (sys.field(k, a + delta) - sys.field(k, a - delta)) / (2 * delta)
        np.testing.assert_allclose(d, finite, atol=7e-7)
        if law == "loops":
            np.testing.assert_allclose(f[-h:], np.repeat(sys.bases[j, 0:1], h, axis=0), atol=2e-15)
            np.testing.assert_allclose(d[-h:], np.repeat(sys.bases[j, 1:2], h, axis=0), atol=2e-14)


def test_no_intermediate_readings_and_exact_pairs():
    with c.installed():
        for law in c.LAWS:
            task = TASKS["curves_" + law + "_strong"]
            bank = task.batches(879, 48, 128)
            validate_bank(task, bank)
            assert list(bank) == ["train", *c.SPLITS]
            for name, (x, y) in bank.items():
                assert not x[:, 1:, :2].any() and not x[:, :-1, 11:14].any() and not y[:, :-1].any()
                assert torch.all(x[..., 6:11].norm(dim=2) <= 3.0)
                if name == "train":
                    expected = c.observe(x.numpy(), c.system(879, law)) + c.mixing.noise(879, 128)
                    np.testing.assert_array_equal(y[:, -1, 0].numpy(), expected.astype("f"))
                else:
                    for entries in (x[..., :2], x[..., 11:14]):
                        assert torch.equal(entries[::2], entries[1::2])
            assert torch.equal(bank["fine"][1][:, -1], bank["mixed"][1][:, -1])
            mild = TASKS["curves_" + law + "_mild"].batches(879, 48)
            for split, other in [("id", "other"), ("mixed", "joint")]:
                for u, v in zip(bank[split], mild[other], strict=True):
                    assert torch.equal(u, v)
            ys = {k: y.numpy() for k, (_, y) in mild.items()}
            assert all(r["response"] == 1 for r in c.summarize(ys, ys).values())


@pytest.mark.parametrize("law", ["circle", "ripple"])
def test_exact_table_reconstruction(law):
    seed = 923
    with c.installed(), torch.no_grad():
        task = TASKS["curves_" + law + "_strong"]
        sys = c.system(seed, law)
        net = models.model(task, 32, "cross7").double().eval()
        x = np.arange(256) * 2 * np.pi / 256
        basis = models.basis(torch.from_numpy(x[:, None]), net.freq).numpy()
        for k, axis in enumerate(sys.axes):
            values = sys.field(np.full(len(x), k), x)
            coeff = np.linalg.lstsq(basis, values, rcond=None)[0]
            np.testing.assert_allclose(basis @ coeff, values, atol=2e-14)
            net.table[k, 1 - axis] = torch.tensor(coeff.T) / 4
        for x, y in task.batches(seed, 64).values():
            torch.testing.assert_close(net(x.double()), y.double(), atol=2e-7, rtol=0)


@pytest.mark.parametrize("kind", models.MODELS)
def test_model_only_reads_the_past(kind):
    torch.manual_seed(88)
    with c.installed():
        task = TASKS["curves_loops_strong"]
        x, y = task.batches(6122, 16, 64)["train"]
        net = models.model(task, 16, kind)
        pred = net(x)
        assert pred.shape == y.shape and not pred[:, :-1].any()
        (pred - y).square().mean().backward()
        with torch.no_grad():
            for w in net.parameters():
                assert w.grad is not None and torch.isfinite(w.grad).all()
                w.add_(0.01 * torch.randn_like(w))
        check_training(net, task, x)
        check_model(net, task, x)
        queries = x.clone()
        queries[:, -1, 13] += np.pi
        torch.testing.assert_close(net(queries), -net(x), rtol=1e-6, atol=1e-6)
