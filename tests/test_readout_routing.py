import pytest
import torch

import readouts
from harness import TASKS
from readouts.models import Sequence
from scripts.readout_routing import SETS, inspect, join, route


def test_join_is_sum_of_selected_changes():
    torch.manual_seed(235)
    a, b = torch.randn(2, 8, 7, 5, dtype=torch.float64)
    pick = torch.rand(8, 7, 1) > 0.5
    last, combined = join(a, b, pick)

    def delta(z):
        return torch.cat([z[:, :1], z[:, 1:] - z[:, :-1]], 1)

    torch.testing.assert_close(combined, torch.where(pick, delta(b), delta(a)).cumsum(1))
    assert torch.equal(last, torch.where(pick, b, a))


@pytest.mark.parametrize("model", SETS["readout"][-1])
@torch.inference_mode()
def test_held_routes_agree_on_unmixed_prefixes_and_leave_no_hooks(model):
    torch.manual_seed(636)
    with readouts.installed():
        net = Sequence(TASKS["readouts_ripple"], 32, model).eval()
    x = torch.from_numpy(readouts.generate(228, "switch", 32))
    z, h, observed = inspect(net, x)
    expected = net.net.head(z + h)
    assert torch.equal(observed, expected)
    for path in (x[:, :2], torch.from_numpy(readouts.generate(228, "long", 32))):
        y = net.path(path)[:, -1, 0]
        assert all(torch.equal(y, p) for p in route(net, path).values())
    result = route(net, x)
    assert torch.equal(observed, net.path(x)) and torch.equal(result["base"], observed[:, -1, 0])
    assert not torch.equal(result["base"], result["last"])
    if model == "swiglu":
        assert torch.equal(result["route"], result["last"])


def test_joint_routing_adjustment_and_zero_comparison():
    from itertools import product
    from scripts.readout_routing_summary import METHODS, GROUPS, compute

    grids = {}
    for name, (_, _, seeds, models) in SETS.items():
        grids[name] = {
            (p, (m, k), s): dict(
                switch=1.3 if k == "base" else 0.8,
                zero_switch=1.0,
                id_ok=not (m == "gru" and s == seeds[0]),
                first=True,
            )
            for p, m, k, s in product(GROUPS[name], models, METHODS, seeds)
        }
    rows, draws = compute(grids)
    assert len(rows) == 2415 and len(draws) == 1260 * 24 + 1155 * 32
    for r in rows:
        expected = 0 if r["model"] == "gru" else (-1 if r["method"] == "base" else 1)
        assert r["direction"] == expected
    assert min(r["p_holm"] for r in rows) == pytest.approx(2415 * 2**-31)
