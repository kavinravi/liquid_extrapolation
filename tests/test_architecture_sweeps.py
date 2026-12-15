"""Independent checks for the aliased tasks and the real-arithmetic sufficient test."""

from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import product

import numpy as np
import pytest
import torch

from harness import TASKS
from research.evaluate import WORLDS, examples, install, machine
from research.policies import Simplex
from scripts.simplex_certificate import S, certify, distinguish, enclosed, exp_minus


@pytest.mark.parametrize("world", WORLDS)
def test_world(world):
    table, colors = machine(world)
    n = len(colors)
    assert torch.equal(table[0], torch.arange(n))
    assert colors.sum() == n // 2
    assert table[2].unique().numel() == (n // 2 if world.startswith("erase") else n)
    # A single current color cannot determine every future color. Two steps suffice here.
    assert colors[table].T.unique(dim=0).size(0) > 2
    assert colors[table[:, table]].reshape(9, n).T.unique(dim=0).size(0) == n
    staged = examples(world, "staged", 512, 14)
    mixed = examples(world, "mixed", 512, 14)
    assert not torch.equal(staged[0], mixed[0])

    def rows(bank):
        x, y = bank
        return sorted(
            xi.tobytes() + yi.tobytes() for xi, yi in zip(x.numpy(), y.numpy(), strict=True)
        )

    assert rows(staged) == rows(mixed)
    x, y = staged
    assert ((y >= 0).sum(1) == 1).all()
    assert ((y >= 0).long().argmax(-1) < torch.tensor([2, 5, 12, 24]).repeat_interleave(128)).all()
    state = x[:, 0, :n].argmax(-1)
    assert (x[:, :, :-1].sum(-1) == 1).all() and x[:, :, -1].unique().numel() == 1
    for t in range(24):
        if t:
            state = table[x[:, t, n:-1].argmax(-1), state]
        assert ((y[:, t] == colors[state]) | (y[:, t] == -100)).all()


def test_action_forward(monkeypatch):
    monkeypatch.setattr("research.evaluate.TASKS", dict(TASKS))
    import research.evaluate as registry

    install()
    install()
    task = registry.TASKS["single_mixed_probe_echo8"]
    a = task.batches(83, 10, 16, case_seed=17)
    b = task.batches(22, 10, 16, case_seed=17)
    for key in a.keys() - {"train"}:
        assert all(torch.equal(u, v) for u, v in zip(a[key], b[key], strict=True))
    x, y = a["space192"]
    assert torch.equal(y[:, -1], a["id"][1][:, -1])
    model = Simplex(task, 32, power=2).double()
    x = x.double()[:, :7]
    logits = model(x)
    h = x[:, 0, :8]
    for i in range(x.shape[1]):
        if i:
            trans = torch.softmax(6 * model.transitions, dim=-1)
            h = torch.stack(
                [v @ trans[s] for v, s in zip(h, x[:, i, 8:-1].argmax(-1), strict=True)]
            )
            h = h.square() / h.square().sum(-1, keepdim=True)
        torch.testing.assert_close(logits[:, i], h @ model.decoder * 8)
    logits[:, 4].sum().backward()
    assert all(p.grad.isfinite().all() and p.grad.abs().sum() > 0 for p in model.parameters())


def test_directed_exponent_and_softmax():
    with localcontext() as ctx:
        ctx.prec = 90
        for t in [0, Fraction(1, 2**48), Fraction(1, 3), Fraction(117, 5), 1, 37, 80, 300]:
            lo, hi = exp_minus(t)
            exact = (-Decimal(t.numerator) / Decimal(t.denominator)).exp() * S
            assert 0 <= lo <= exact <= hi <= S
        row = np.array([-0.2731, 0, 0.09, 0.918], dtype=np.float32)
        obs = [(Decimal(float(x)) * 6).exp() for x in row]
        for (lo, hi), p in zip(enclosed(row, 6), obs, strict=True):
            assert lo <= p * S / sum(obs) <= hi
    with pytest.raises(ValueError):
        exp_minus(-1)


def test_product_vertices_independent():
    n = 4
    table = np.array([[0, 1, 2, 3], [1, 2, 3, 0], [2, 0, 0, 1]])
    w = np.eye(n)[table] * 0.3 + np.random.default_rng(43).normal(0, 0.013, (3, n, n))
    dec = np.eye(2)[[0, 0, 1, 1]]
    out = certify(w, dec)
    assert out["power"] is not None and out["table"] == table.tolist()
    assert Fraction(out["margin"]) == 8 * Fraction(98, 100)
    dyn = np.exp(6 * w)
    dyn /= dyn.sum(-1, keepdims=True)
    worst = 0
    for a, b, i, k in product(range(3), range(3), range(n), range(n)):
        p = (0.99 * np.eye(n)[i] + 0.01 * np.eye(n)[k]) @ (0.999 * dyn[a] + 0.001 * dyn[b])
        ratio = np.delete(p, table[a, i]).max() / p[table[a, i]]
        worst = max(ratio, worst)
        q = out["power"]
        assert p[table[a, i]] ** q / (p**q).sum() >= 0.991
    assert float(Fraction(out["ratio"])) == pytest.approx(worst, abs=1e-14)
    assert certify(w, np.zeros_like(dec))["power"] is None
    assert certify(np.zeros_like(w), dec)["power"] is None
    with pytest.raises(ValueError):
        certify(w * np.nan, dec)


def test_equivalence_and_shortest_word():
    t = [[0, 1, 2], [1, 2, 0], [0, 1, 2]]
    y = [0, 0, 1]
    assert distinguish((t, y), (t, y)) is None
    assert distinguish((t, y), (t, [1, 0, 1])) == [0]
    assert distinguish((t, y), ([t[0], [0, 2, 0], t[2]], y)) == [0, 1, 1]
    assert distinguish((t, [0, 0, 0]), ([t[0]] * 3, [0, 0, 0])) is None


def test_passive_identification_and_all_steps():
    from scripts.action_analysis import passive, roll, scores, symbols, trace
    from supplement.transfer import encode

    t, colors = machine("echo8")
    starts = torch.arange(8).repeat_interleave(27)
    word = torch.tensor(list(product(range(3), repeat=3))).repeat(8, 1)
    x, states = encode(t, starts, word)
    y = colors[states].numpy()
    ref = passive(x.numpy(), y)
    assert ref["table"] == t.tolist() and ref["colors"] == colors.tolist()
    start, ops = symbols(x.numpy())
    np.testing.assert_array_equal(trace(t.numpy(), start, ops), states.numpy())
    pred = roll(3 * np.eye(8)[t.numpy()], np.eye(2)[colors.numpy()], start, ops, 64)
    assert scores(pred, y)["exact"] == 1
    y[:, :3] = -100
    assert passive(x.numpy(), y)["table"] is None
    with pytest.raises(ValueError, match="Conflicting"):
        passive(x[:2].numpy(), np.array([[0], [1]]))


def test_fixed_witnesses_are_checkable_without_checkpoints():
    import json
    from pathlib import Path
    from scripts.soft_witness import verify

    path = Path(__file__).resolve().parents[1] / "results/sweeps/sparse_pilot/witnesses.json"
    cases = json.loads(path.read_text())["fits"]
    assert len(cases) == 5
    for item in cases.values():
        assert verify(item) > 0.34
    with pytest.raises(ValueError, match="Unproven"):
        verify(item | {"lower": "10"})
    with pytest.raises(ValueError, match="Illegal"):
        verify(item | {"sequence": [0, -1]})
