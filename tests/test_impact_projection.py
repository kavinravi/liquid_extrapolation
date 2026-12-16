import numpy as np
import pytest
import torch

import impact
from harness import TASKS
from scripts import impact_projection as p
from scripts import mixing_response as r, mixing_twins


def test_wiring_without_assuming_numeric_type_order():
    phases = impact.m.phases(471)
    order = [2, 0, 3, 1]
    goal = p.true_table(phases)[order]
    tables, source = p.project(goal)
    np.testing.assert_array_equal(source, [1, 0, 1, 0])
    for w in tables.values():
        torch.testing.assert_close(w, goal)
    z = goal + torch.randn(4, 16, generator=torch.Generator().manual_seed(691)) * 0.06
    out, src = p.project(z)
    assert torch.equal(src, source)
    assert p.distance(out["circle"], goal) <= p.distance(out["block"], goal) <= p.distance(z, goal)
    for name in ("circle", "unit"):
        second, _ = p.project(out[name])
        torch.testing.assert_close(second[name], out[name])
    assert torch.allclose(out["unit"].norm(dim=1), goal.norm(dim=1))
    with pytest.raises(ValueError):
        p.project(torch.zeros_like(z))


def test_projection_matches_reference():
    theta = impact.m.phases(721)
    sample, _ = r.sample(51, 3.0, 56)
    x = sample.reshape(-1, 32, 12)
    y = p.predictor(torch.from_numpy(x), p.true_table(theta))
    truth = torch.from_numpy(mixing_twins.targets(x, theta))
    torch.testing.assert_close(y, truth, rtol=0, atol=1e-8)
    assert all(r["response"] == 1 for r in p.scores(y, truth))


@pytest.mark.parametrize("kind", p.PARENTS)
def test_factorization_and_projection_identity(kind):
    sample, _ = r.sample(899, 3.0, 56)
    x = torch.from_numpy(sample.reshape(-1, 32, 12))
    torch.manual_seed(532)
    truth = p.true_table(impact.m.phases(238))
    with impact.installed(), torch.no_grad():
        net = p.models.model(TASKS["impact_strong_iid"], 32, kind).net.double().eval()
        for w in net.parameters():
            w.add_(0.025 * torch.randn_like(w))
        actual = p.coefficients(net, x)
        torch.testing.assert_close(net(x)[..., 0], p.predictor(x, actual), rtol=0, atol=1e-10)
        if kind == "tied":
            return
        outputs, mean, grouped = p.collapse(net)
        stats = p.local_effects(grouped, mean, truth, 3.0)
        if kind in p.NETS:
            assert stats["context"] > 0
            torch.testing.assert_close(outputs["first"][x[:, 0, 2:6].argmax(1)], actual[:, 0])
            torch.testing.assert_close(outputs["last"], grouped[-1].mean(0))
            torch.testing.assert_close(mean, grouped.mean((0, 1)))
            assert p.distance(grouped, mean) <= p.distance(grouped, outputs["first"])
        else:
            assert stats["context"] == 0
