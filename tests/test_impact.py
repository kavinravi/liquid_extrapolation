import numpy as np
import pytest
import torch

import impact as i
from harness.evaluation import check_model, check_training
from harness.tasks import get_task, validate_bank
from impact.models import MODELS, model


def test_paired_task_keeps_controls_and_noise():
    with i.installed():
        tasks = [get_task("impact_mild_" + k) for k in i.DESIGNS]
        data = [t.batches(2, 16, 64) for t in tasks]
        for task, bank in zip(tasks, data, strict=True):
            validate_bank(task, bank)
            for k, (x, y) in bank.items():
                assert torch.equal(i.pack(i.unpack(x)), x)
                if k != "train":
                    for a, b in zip(data[0][k], (x, y), strict=True):
                        assert torch.equal(a, b)
                if k != "train" or task != tasks[0]:
                    first, second = x.chunk(2, -1)
                    assert torch.equal(first[..., :2], second[..., :2])
                    assert torch.equal(first[..., 8:], second[..., 8:])
                    assert not torch.equal(first[..., 2:8], second[..., 2:8])
        (a, b), (x, y), (xf, yf) = [d["train"] for d in data]
        assert torch.equal(x, xf) and torch.equal(i.transform(y), yf)
        assert torch.equal(i.unpack(a)[..., 2:8], i.unpack(x)[..., 2:8])
        assert torch.equal(b[..., 0], y[..., 0])
        for c, d in ((a, b), (x, y)):
            noise = i.unpack(d)[:, -1, 0].numpy() - i.m.observe(i.unpack(c).numpy(), i.m.phases(2))
            np.testing.assert_allclose(noise, i.m.noise(2, len(noise)), atol=1e-7)
        strong = get_task("impact_strong_iid").batches(2, 16)
        for dst, src in (("other", "id"), ("joint", "mixed")):
            for x, y in zip(strong[src], data[0][dst], strict=True):
                assert torch.equal(x, y)


def test_focus_and_response():
    y = torch.tensor([[1.4, -0.8], [2.9, 3.1]], dtype=torch.float64)
    average = y.mean(-1)
    half_diff = (y[:, 0] - y[:, 1]) / 2
    torch.testing.assert_close(
        i.transform(y).square().mean(-1), (average**2 + 9 * half_diff**2) / 5
    )
    labels = {"id": y[:, None].numpy()}
    assert i.summarize(labels, labels)["id"]["response"] == 1
    assert i.summarize({"id": np.zeros_like(labels["id"])}, labels)["id"]["response"] == 0


def test_table_can_represent_unknown_axis_and_phase():
    seed = 812
    with i.installed(), torch.no_grad():
        task = get_task("impact_strong_paired")
        net = model(task, 32, "table_live").double().eval()
        table = net.net.table.view(4, 2, 2, 4)
        for k, a in enumerate(i.m.phases(seed)):
            j = 1 - k // 2
            c, s = np.cos(a) / 4, np.sin(a) / 4
            table[k, j, 0, k // 2] = s
            table[k, j, 0, k // 2 + 2] = c
            table[k, j, 1, k // 2] = c
            table[k, j, 1, k // 2 + 2] = -s
        for x, y in task.batches(seed, 32).values():
            torch.testing.assert_close(net(x.double()), y.double(), rtol=0, atol=1e-7)


@pytest.mark.parametrize("kind", MODELS)
def test_neither_branch_can_leak_to_the_other(kind):
    torch.manual_seed(177)
    with i.installed():
        t = get_task("impact_strong_focus")
        x, y = t.batches(4, 6, 8)["train"]
        net = model(t, 16, kind)
        check_training(net, t, x)
        check_model(net, t, x)
        pred = net.train()(x)
        (pred - y).square().mean().backward()
        for p in net.parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all()
            p.data.add_(0.005 * torch.randn_like(p))
        net.eval()
        p = net(x)
        assert not p[:, :-1].any()
        assert torch.equal(i.transform(p), net.train()(x))
        net.eval()
        changed = x.clone()
        changed[:, :, 12:] = x.flip(0)[:, :, 12:]
        assert torch.equal(p[..., 0], net(changed)[..., 0])
        swapped = torch.cat(x.chunk(2, -1)[::-1], -1)
        torch.testing.assert_close(p.flip(-1), net(swapped), atol=1e-6, rtol=1e-6)


def test_comparisons_use_both_short_checks_only_for_transfer():
    from scripts import impact_summary as s

    choices = list(s.comparisons())
    assert len(choices) == len(set(choices)) == 450
    assert all(a != c or x != y for _, a, x, c, y in choices)
    row = dict(
        n=32,
        qualified=32,
        wins=32,
        benefit=0.5,
        low=0.3,
        high=0.7,
        p_holm=0.01,
        candidate=0.1,
        baseline=0.6,
        ties=0,
        metric="mixed",
    )
    assert s.decision(row) == 1
    assert not s.decision(row | {"qualified": 31})
    assert not s.decision(row | {"benefit": 0.009, "metric": "response_id"})
    assert s.decision(row | {"wins": 0, "benefit": -0.5, "low": -0.7, "high": -0.3}) == -1
    assert not s.decision(row | {"candidate": 6.0, "baseline": 6.5})
