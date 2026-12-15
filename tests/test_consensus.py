import json
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from carry import Carry
from consensus import Majority, vote
from mixture import Mixture
from research.evaluate import examples
from research.policies import Simplex
from scripts.probe_design import candidates, choose
from scripts.vote_scores import panels


def test_vote_exact_and_derivative():
    p = torch.tensor([0.08, 0.16, 0.31, 0.45], dtype=torch.float64)
    target = torch.zeros_like(p)
    for i, j, k in product(range(4), repeat=3):
        target[j if j == k else i] += p[i] * p[j] * p[k]
    torch.testing.assert_close(vote(p, 1), target)
    x = torch.full((4,), 0.25, dtype=torch.float64)
    jac = torch.autograd.functional.jacobian(lambda a: vote(a, 1), x)
    torch.testing.assert_close(jac @ (p - x), 1.25 * (p - x))
    eye = torch.eye(4)
    torch.testing.assert_close(vote(eye, 4), eye)
    q = torch.linspace(0, 1, 201, dtype=torch.float64)
    torch.testing.assert_close(vote(torch.stack([q, 1 - q], -1), 1)[:, 0], q * q * (3 - 2 * q))


@pytest.mark.parametrize("rounds", [1, 2, 4])
def test_readout_before_vote_preserves_carry(rounds):
    task = SimpleNamespace(classification=True, name="example", input_dim=12, output_dim=2)
    early = Carry(task, 32, rounds=rounds)
    late = Majority(task, 32, rounds=rounds)
    row = Majority(task, 32, rounds=rounds, rows=True)
    plain = Simplex(task, 32)
    for model in (late, row, plain):
        model.load_state_dict(early.state_dict())
    x, _ = examples("echo8", "mixed", 10, 74)
    first = early(x)
    torch.testing.assert_close(first[:, :2], plain(x)[:, :2])
    torch.testing.assert_close(row(x)[:, :2], late(x)[:, :2])
    assert (late(x)[:, 2:] - row(x)[:, 2:]).abs().max() > 1e-6
    h = x[:, 0, :8]
    matrices = early.coefficients()
    correct = late(x)
    for i, a in enumerate(x[:, 1:, 8:-1].argmax(-1).T, 1):
        p = torch.stack([y @ matrices[k] for y, k in zip(h, a, strict=True)])
        torch.testing.assert_close(first[:, i], 8 * p @ early.decoder)
        h = vote(p, rounds)
        torch.testing.assert_close(correct[:, i], 8 * h @ early.decoder)
    first.sum().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in early.parameters())


def test_candidates_and_choice():
    bank = json.loads('{"2":[[1,2,1]],"3":[[1,2,1],[3,0]]}')
    words = candidates(bank)
    assert words.shape == (4, 24)
    assert all(list(w[w != 0]) in ([1, 2, 1], [3]) for w in words)
    gaps = np.array([[1, 1, 0, 0], [1, 0, 0, 1], [0.1, 0, 1, 1], [0, 1, 1, 0]])
    assert list(choose(gaps, 2)) == [(0, 2, 2), (2, 2, 4)]


@pytest.mark.parametrize(
    "how",
    [
        {},
        {"square": True},
        {"rounds": 2},
        {"rounds": 2, "rows": True},
        {"rounds": 2, "early": True},
        {"square": True, "early": True},
    ],
)
def test_probability_head(how):
    task = SimpleNamespace(classification=True, name="example", input_dim=12, output_dim=2)
    member = Mixture(task, 32, **how)
    if how.get("early"):
        other = Carry(task, 32, **{k: v for k, v in how.items() if k != "early"})
    elif how.get("rounds"):
        other = Majority(task, 32, **how)
    else:
        other = Simplex(task, 32, power=2 if how else 1)
    other.load_state_dict(member.state_dict())
    with torch.no_grad():
        other.decoder.copy_((8 * member.decoder).softmax(-1) / 8)
    x, _ = examples("echo8", "mixed", 10, 12)
    y = member(x)
    torch.testing.assert_close(y.exp(), other(x))
    torch.testing.assert_close(y.exp().sum(-1), torch.ones_like(y[..., 0]))
    y.sum().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in member.parameters())


@pytest.mark.parametrize("name", ["echo8", "echo12", "echo16", "erase12"])
def test_short_and_long_panels(name):
    bank = panels(name)
    x, y = bank["short"]
    n = x.shape[-1] - 4
    commands = x[:, 1:, n:-1].argmax(-1).view(6, 8, 23)
    assert x.shape == (48, 24, n + 4)
    assert bank["long"][0].shape == (2 * n, 2048, n + 4)
    assert torch.equal(y[:8, -1], y[32:40, -1])
    assert torch.equal(commands[0].sort(-1).values, commands[3].sort(-1).values)
    assert not commands[5].any()
    assert torch.equal(x[:, 0, :], x[:8, 0, :].repeat(6, 1))
    assert torch.equal(panels(name)["long"][1], bank["long"][1])
