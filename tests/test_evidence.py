import itertools

import numpy as np
import pytest
import torch

from evidence import SYSTEMS, generate, installed, posterior
from evidence.models import Controller, filter_path, model
from harness import TASKS
from harness.tasks import validate_bank


@pytest.mark.parametrize("system", SYSTEMS)
def test_generation(system):
    with installed():
        task = TASKS["evidence_" + system]
        bank = task.batches(27, 12, 10)
        validate_bank(task, bank)
        x, sign, z, u = generate(system, 27, 10, "train")
        assert torch.equal(bank["train"][0], torch.from_numpy(x))
        assert torch.equal(bank["train"][1][..., 0], torch.from_numpy(sign).float())
        dt = x[..., 6].astype(float)
        k, g = SYSTEMS[system]
        assert np.array_equal(
            sign[:, 1:] != sign[:, :-1], u[:, 1:] < 0.5 * (1 - np.exp(-k * dt[:, 1:]))
        )
        np.testing.assert_array_equal(
            x[..., 4], (z + (x[..., :4] @ np.asarray(g)) * np.sqrt(dt) * sign).astype(np.float32)
        )
        assert not torch.equal(bank["train"][0], bank["id"][0][:10])
        assert torch.equal(bank["weak"][1], -bank["mirror"][1])
        for key in ("weak", "uneven", "mild"):
            assert torch.allclose(
                bank[key][0][..., -1].double().sum(1), torch.ones(12, dtype=torch.double)
            )
        for example in ("id", "uneven"):
            v = bank[example][0][:2, :7].numpy()
            t = posterior(v, k, g)
            # Explicit posterior sum on every prefix, no recurrent implementation.
            for idx, row in enumerate(v):
                d = row[:, 6].astype(float)
                b = row[:, :4] @ np.array(g) * np.sqrt(d)
                for n in range(1, 8):
                    paths = np.array(list(itertools.product((-1, 1), repeat=n)))
                    p = np.prod(1 + np.exp(-k * d[1:n]) * paths[:, 1:] * paths[:, :-1], axis=1)
                    p *= np.exp(-0.5 * ((row[:n, 4] - paths * b[:n]) ** 2).sum(1))
                    assert t[idx, n - 1] == pytest.approx(p @ paths[:, -1] / p.sum(), abs=1.0e-12)


def test_equal_initialization():
    with installed(), torch.random.fork_rng():
        states = []
        for kind in ("affine", "bounded", "linear", "feedback"):
            torch.manual_seed(1)
            net = model(TASKS["evidence_array"], 32, kind=kind)
            states.append(net.state_dict())
        for k, v in states[0].items():
            if k.startswith("cell."):
                k = "cell." + k
            assert all(torch.equal(s[k], v) for s in states[1:])


def test_teacher_and_gradients():
    with installed(), torch.random.fork_rng():
        torch.manual_seed(1)
        x, y = TASKS["evidence_array"].batches(17, 12)["uneven"]
        net = Controller(32, "table", "feedback").double()
        with torch.no_grad():
            k, g = SYSTEMS["array"]
            net.table[:, 0] = torch.tensor(g, dtype=torch.double) / 4
            net.table[:, 1] = np.log(np.expm1(k)) / 4
        torch.testing.assert_close(net(x.double()), y.double(), atol=4e-7, rtol=0)
        score = 0.2 * torch.randn(2, 7, 3, dtype=torch.double)
        decay = torch.rand_like(score)
        a = score.requires_grad_()
        b = decay.requires_grad_()
        assert torch.autograd.gradcheck(lambda v, t: filter_path(v, t, "feedback"), (a, b))
        full = filter_path(a, torch.ones_like(b), "feedback")
        torch.testing.assert_close(
            full, filter_path(a, torch.ones_like(b), "linear"), atol=1e-14, rtol=0
        )
        torch.testing.assert_close(
            full[:, :1], filter_path(a, b, "bounded")[:, :1], atol=1e-14, rtol=0
        )
        assert not torch.allclose(full, filter_path(a, b, "feedback"))


@pytest.mark.parametrize("kind", ["feedback", "linear", "bounded", "sum"])
def test_filter_odd(kind):
    with torch.random.fork_rng():
        torch.manual_seed(3)
        x, _, _, _ = generate("array", 13, 5, "weak")
        v = torch.from_numpy(x)
        a = Controller(16, "swiglu", kind).eval()
        y = v.clone()
        y[..., 4:6].neg_()
        torch.testing.assert_close(a(y), -a(v), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(a(v[:, :20]), a(v)[:, :20], atol=1e-6, rtol=1e-5)
