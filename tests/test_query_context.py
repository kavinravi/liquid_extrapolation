import pytest
import torch

from scripts.clock_queries import extract
from scripts.query_context import CONTROLS, contrasts, tapes


def test_interventions_hold_commands_and_break_history():
    def net(v):
        y = torch.stack((v[..., 2], v[..., 2].square()), -1)
        return 0.45 * v[..., :2] + y + 0.05 * y.cumsum(1)

    x, y, _ = extract(net)["self"]
    data = {k: (a, b) for k, a, b in tapes(net, x, y)}
    assert len(data) == 10
    for name in ("reset", "fresh", "uniform"):
        a, b = data[name]
        assert torch.equal(a.reshape_as(x)[..., 2:], x[..., 2:])
        assert torch.equal(b.reshape_as(y), net(a.reshape(-1, 1, 5)).reshape_as(y))
    assert torch.equal(data["reset"][0].reshape_as(x), x)
    assert not torch.equal(data["reset"][1].reshape_as(y), y)
    a, b = data["fresh"]
    assert torch.equal(a[:, 1:, :2], b[:, :-1])
    assert not torch.equal(a, x)
    a, b = data["shuffle"]
    assert torch.equal(a.flatten(0, 1).unique(dim=0), x.flatten(0, 1).unique(dim=0))
    assert torch.equal(b, net(a))
    assert torch.equal(data["n2"][1], y[:2])
    with pytest.raises(ValueError):
        list(tapes(net, x, y + 1))


def test_context_comparisons_require_paired_eligibility():
    rows = [
        dict(
            model=m,
            seed=s,
            shift=h,
            cohort=k,
            qualified=s != 3 or k != "uniform",
            joint=1 if k == "self" else 2,
        )
        for m in range(5)
        for s in range(12)
        for h in ("half", "near")
        for k in (*CONTROLS, "self")
    ]
    tests = contrasts(rows, range(5), range(12))
    assert len(tests) == 20
    assert all(t["passes"] == (t["control"] != "uniform") for t in tests)
