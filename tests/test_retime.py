import pytest
import torch

from harness import build_model
from retime import gain


@pytest.mark.parametrize("rule", ("unit", "power", "linear", "odds"))
def test_native_gru_value_and_gradient(rule):
    torch.manual_seed(13)
    reference = build_model("switching", "gru", 8).double()
    torch.manual_seed(13)
    timed = build_model(
        "switching", dict(factory="retime:retime", kwargs=dict(rule=rule)), 8
    ).double()
    x = torch.randn(5, 17, 4, dtype=torch.double)
    x[..., -1] = torch.rand(5, 17) if rule == "unit" else 0.25
    x.requires_grad_()
    a, b = reference(x), timed(x)
    torch.testing.assert_close(a, b, atol=1e-13, rtol=1e-12)
    ga = torch.autograd.grad(a.sum(), [x, *reference.parameters()])
    gb = torch.autograd.grad(b.sum(), [x, *timed.parameters()])
    for j, (u, v) in enumerate(zip(ga, gb, strict=True)):
        if j == 0 and rule != "unit":
            u, v = u[..., :-1], v[..., :-1]
        torch.testing.assert_close(u, v, atol=2e-12, rtol=1e-11)


def test_frozen_gates():
    x = torch.tensor([-1000, -1, 0, 1, 1000], dtype=torch.double)
    for rule in ("power", "linear", "odds"):
        assert (gain(x, 0.0, rule) == 0).all()
        a = 1 - gain(x, 0.3, rule)
        b = 1 - gain(x, 1.1, rule)
        c = 1 - gain(x, 1.4, rule)
        assert torch.allclose(a * b, c) == (rule == "power")
    assert gain(x, 2, "linear")[0] > 1
    with pytest.raises(ValueError):
        gain(x, 1.0, "missing")


def test_gate_contrasts():
    from scripts.time_gates import PAIRS, contrasts

    seeds = range(12)
    rows = [
        dict(model=m, seed=s, spread=d, error=0.02 + 0.01 * (m == "unit" and d == 20), id_ok=True)
        for m in sorted({m for pair in PAIRS for m in pair})
        for s in seeds
        for d in (4, 20)
    ]
    results, pairs = contrasts(rows, seeds)
    assert len(pairs) == 108 and len(results) == 9
    assert [r["passes"] for r in results] == [True] * 3 + [False] * 6
    assert results[0]["benefit"] == pytest.approx(0.01)
    rows[0]["id_ok"] = False
    assert sum(r["joint_id"] < 12 for r in contrasts(rows, seeds)[0]) == 1
    with pytest.raises(ValueError, match="Duplicate"):
        contrasts(rows + rows[:1], seeds)
