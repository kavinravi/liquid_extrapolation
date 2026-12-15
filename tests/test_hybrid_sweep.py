import pytest
import torch

from harness import build_model, get_task
from hybrids.cells import Depth, TwoStage, hybrid, scan


def test_scan_and_gradient():
    g = torch.Generator().manual_seed(4429)
    raw = torch.randn((3, 6, 8), generator=g, dtype=torch.float64, requires_grad=True)
    dt = torch.rand((3, 6, 1), generator=g, dtype=torch.float64, requires_grad=True)
    h = scan(raw, dt)
    rate, value = raw.chunk(2, -1)
    a = -torch.log1p(rate.exp()) * dt
    total = torch.cumsum(a, 1)
    drive = (1 - a.exp()) * value.tanh()
    # Direct expansion of every path, independent of the iterative implementation.
    expected = (drive * (-total).exp()).cumsum(1) * total.exp()
    torch.testing.assert_close(h, expected)
    torch.testing.assert_close(scan(raw, dt, False), drive)

    def grads(z):
        return torch.autograd.grad(z.square().sum(), (raw, dt))

    for i, j in zip(grads(h), grads(expected), strict=True):
        torch.testing.assert_close(i, j)


def test_stage_carry_and_depth_are_distinct():
    torch.manual_seed(129)
    x = torch.randn(2, 7, 12)
    changed = x.clone()
    changed[:, 0] = 0
    dt = torch.ones(2, 7, 1)
    for gated in (True, False):
        f = Depth(12, gated=gated)
        assert torch.equal(f(x, dt)[:, 1:], f(changed, dt * 8)[:, 1:])
    for carry in (True, False):
        f = TwoStage(12, clock=1, carry=carry)
        assert not torch.equal(f(x, dt)[:, 1:], f(changed, dt)[:, 1:])
        assert torch.count_nonzero(f(x, dt * 0)) == 0


@pytest.mark.parametrize("kind", ["TwoStage", "LowRank", "Stack", "Depth", "Paired"])
@pytest.mark.parametrize("place", ["first", "last", "both"])
def test_same_trunk(kind, place):
    task = get_task("switching")
    torch.manual_seed(902)
    base = build_model(task, "swiglu", 32)
    torch.manual_seed(902)
    net = hybrid(task, 32, kind=kind, placement=place)
    before = base.state_dict()
    after = net.state_dict()
    for key, w in before.items():
        if ".sub." in key and (place == "both" or key.startswith(place + ".")):
            continue
        assert torch.equal(w, after[key])

    def params(m):
        return sum(p.numel() for p in m.parameters())

    assert abs(params(net) / params(base) - 1) < 0.06
    x = torch.randn(3, 5, 4)
    x[:, :, -1] = 0.25
    pred = net(x)
    torch.testing.assert_close(net(x[:, :2]), pred[:, :2], atol=1e-6, rtol=1e-6)
    pred.square().sum().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())


def test_frozen_gate_interventions():
    from scripts.refinement import Intervention

    x = torch.randn(4, 9, 8)
    dt = torch.rand(4, 9, 1)
    base = TwoStage(8, clock=0.25)
    assert torch.equal(Intervention(base, "native")(x, dt), base(x, dt))
    for mode, kwargs in [("both", dict(constant=True)), ("no_carry", dict(carry=False))]:
        control = TwoStage(8, clock=0.25, **kwargs)
        control.load_state_dict(base.state_dict())
        assert torch.equal(Intervention(base, mode)(x, dt), control(x, dt))
    unit = torch.full_like(dt, 0.25)
    for mode in ("first", "second"):
        assert torch.equal(Intervention(base, mode)(x, unit), base(x, unit))


def test_pilot_and_placement_comparisons():
    from pathlib import Path
    from scripts.sweep_contrasts import analyze, comparisons

    p = Path(__file__).resolve().parents[1] / "results/sweeps"
    for kind, n in [("clock", 20), ("hybrid", 7)]:
        rows, individual = analyze(kind, p / (kind + "_pilot") / "report")
        assert len(rows) == len(individual) == n
        assert all(r["n"] == 1 and "p" not in r and "p_holm" not in r for r in rows)
    assert len(set(comparisons("placement", ["switching", "register", "pendulum"]))) == 27
