from collections import Counter

import pytest
import torch
from contexts import COUNT, META, Prompt, episodes
from curricula import (
    BATCH,
    NAMES,
    STEPS,
    METHODS,
    SOURCES,
    emphasize,
    installed,
    prepare,
)
from harness import TASKS, evaluation
from harness.plan import assignment
from harness.tasks import validate_bank


def test_training_schedule_devices():
    assert len(NAMES) == 29
    assert Counter(assignment(t, s, 4) for t in NAMES for s in range(75087, 75091)) == {
        i: 29 for i in range(4)
    }


@pytest.mark.parametrize("method", METHODS + SOURCES)
def test_training_changes_only_the_intended_channels(method):
    with installed():
        task = TASKS[f"course912_valve_{method}"]
        data = task.batches(147, 6, BATCH, case_seed=152)
        validate_bank(task, data)
        assert all(
            torch.equal(a, b)
            for k, pair in episodes("valve", 152, 6).items()
            for a, b in zip(pair, data[k], strict=True)
        )
        x, y = data["train"]
        raw, target = episodes("valve", 147, BATCH, True)
        v = x[:, 0, :META].view(-1, COUNT, 4)
        orig = raw[:, 0, :META].view(-1, COUNT, 4)
        assert torch.equal(x[..., META:], raw[..., META:])
        assert torch.equal(v[..., [0, 1, 3]], orig[..., [0, 1, 3]])
        assert torch.equal(y, target) == (method == "inputs")
        assert torch.equal(x, raw) == (method == "targets")
        if method in SOURCES:
            a, b = episodes("direct", 147, BATCH, True)
            assert torch.equal(a, x) and torch.equal(y, b)
        if method == "gain":
            assert torch.equal(y, target * 1.5)
            assert torch.equal(v[..., 2], orig[..., 2] * 1.5)
        net = Prompt(task, 8, spec="gru")
        evaluation.check_training(net, task, x)
        evaluation.evaluate(net, task, bank=data)


def test_lead_is_invertible_and_causal():
    x, y = episodes("lag", 10, 8, True)
    dt, y = x[..., -1], y[..., 0]
    for alpha in (0, 0.6, 1):
        r = emphasize(y, dt, alpha)
        assert torch.equal(r[:, :7], emphasize(y[:, :7], dt[:, :7], alpha))
        v = torch.zeros(len(x))
        for i in range(COUNT):
            d = 0.5 * alpha / dt[:, i]
            v = (r[:, i] + d * v) / (1 + d)
            torch.testing.assert_close(y[:, i], v)


@pytest.mark.parametrize("order, shuffled", [("lead", "shuffle"), ("source", "random")])
def test_same_batches_and_raw_final_quarter(monkeypatch, order, shuffled):
    # Encode the index in a command and a constant offset in the source labels.
    n = STEPS * BATCH
    x = torch.zeros(n, 1, META + 3)
    x[:, 0, META] = torch.arange(n)
    x[:, 0, -1] = x[:, 0, 3:META:4] = 1
    y = torch.ones(n, 1, 1)
    monkeypatch.setattr("curricula.episodes", lambda *a, **kw: (x, y * 1.5))
    a, b = prepare(x.clone(), y.clone(), order, 3)
    c, d = prepare(x.clone(), y.clone(), shuffled, 3)
    i = c[:, 0, META].long()
    assert torch.equal(i.sort().values, torch.arange(n))
    assert torch.equal(i.view(-1, BATCH) % BATCH, torch.arange(BATCH).expand(STEPS, -1))
    assert torch.equal(a[i], c) and torch.equal(b[i], d)
    assert not torch.equal(a, c)
    assert torch.equal(c[-n // 4 :], x[-n // 4 :])
    assert torch.equal(d[-n // 4 :], y[-n // 4 :])
    assert (b[::BATCH] - 1).sum() == (prepare(x, y, "abrupt", 3)[1][::BATCH] - 1).sum()
    assert b[1024 * BATCH - 1] == 1.5 and b[1280 * BATCH] < 1.25
    with pytest.raises(ValueError):
        prepare(x[:3], y[:3], "unknown", 3)
    with pytest.raises(ValueError):
        prepare(x[:33], y[:33], order, 3)
