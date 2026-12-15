import torch
import pytest

from coordinates import Control
from deformations import installed
from harness import get_task
from transport import Transport


@pytest.mark.parametrize("kind", ["linear", "global"])
def test_control_coordinates(kind):
    with installed():
        task = get_task("sensor_low")
    torch.manual_seed(42)
    net = Control(task, 32, kind=kind).double()
    torch.manual_seed(42)
    base = Transport(task, 32, nonlinear=True).double()
    for p, q in zip(net.parameters(), base.parameters(), strict=True):
        assert torch.equal(p, q)
    a, b, u, v = torch.randn(4, 32, 2, dtype=torch.double)
    c = net.coordinates
    torch.testing.assert_close(c(c(a, u), u, True), a)
    if kind == "global":
        assert torch.equal(c(a, u), c(a, v))
        assert not torch.allclose(c(a, u), base.coordinates(a, u))
    else:
        torch.testing.assert_close(c((a + b) / 2, (u + v) / 2), (c(a, u) + c(b, v)) / 2)
        assert not torch.equal(c(a, u), c(a, v))


def test_twelve_system_family_keeps_failures():
    from scripts.coordinates import BASELINES, contrasts

    rows = [
        dict(
            kind=k,
            model=m,
            seed=s,
            shift=h,
            qualified=m != "global",
            joint=(None if s == 2 and m == "linear" else 0.1 if m == "warp" else 0.3),
            floor=0.4,
        )
        for k in ("sensor", "twist")
        for m in ("warp", *BASELINES[:-1])
        for s in range(12)
        for h in ("half", "near")
    ]
    tests, pairs = contrasts(rows, range(12))
    assert len(tests) == 12 and len(pairs) == 144
    assert all(r["passes"] == (r["baseline"] not in ("linear", "global")) for r in tests)
    assert all(r["p"] == 1 for r in tests if r["baseline"] == "linear")
