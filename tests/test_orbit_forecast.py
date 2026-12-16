import numpy as np
import pytest
import torch

import orbits
from charted import OrbitModel
from orbits.models import Predictor
from scripts import orbit_forecast as fo


def task():
    return orbits.OrbitTask("orbits_two_half", "paths", 5, 4, "short", "rmse")


@pytest.mark.parametrize("family", orbits.FAMILIES)
def test_teacher_and_pairs(family):
    q = fo.queries(43991, family, "half", 8)
    for d in orbits.DESIGNS:
        other = fo.queries(43991, family, d, 8)
        for k in q:
            if k in ("t", "r", "goal"):
                assert torch.equal(q[k][[0, 2]], other[k][[0, 2]])
            else:
                assert torch.equal(q[k], other[k])
    x = q["x"].numpy()

    def flow(h):
        return orbits.exact(x, np.full(len(x), h), orbits.system(43991, family))

    h = 1e-6
    np.testing.assert_allclose((flow(h) - flow(-h)) / (2 * h), q["velocity"], atol=2e-9)
    for k in fo.SIZES:
        torch.testing.assert_close(q["target1"][0], q["target" + str(k)][-1])
        if k >= 16:
            assert q[f"steps{k}"].max() < 1


def test_exact_fit_on_one_circle():
    q = fo.queries(43991, "moving", "half", 12)
    net = Predictor(task(), 32, "joint").double()
    law, (a, b, c, r), _ = orbits.system(43991, "moving")
    with torch.no_grad():
        net.net.raw.copy_(torch.tensor(law) * net.net.j[:, None])
        net.net.offset.fill_(a)
        net.net.rate.fill_(np.arctanh(r / 1.6) / 4)
        net.net.speed.copy_(torch.tensor([b, c]))
    result, variants, _ = fo.assess(net, q)
    assert not variants
    assert (
        max(result[k] for k in ("short", "long", "defect_second", "path_long_16", "path_far_64"))
        < 1e-11
    )
    assert result["velocity"] < 1e-6


@pytest.mark.parametrize("frame", ["learned", "physical", "fourier", "average", "field"])
def test_frozen_weights(frame):
    q = fo.queries(43991, "moving", "pair", 8)
    model = (
        Predictor(task(), 32, "field")
        if frame == "field"
        else OrbitModel(task(), 32, frame=frame, steps=2)
    )
    gen = torch.Generator().manual_seed(43991)
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(std=0.012, generator=gen)
    r, variants, raw = fo.assess(model, q, check=True)
    assert len(variants) == (0 if frame == "field" else 6)
    assert getattr(model, "frame", frame) == frame
    assert r["solver_delta"] < 2e-8 and r["velocity_delta"] < 2e-6
    assert r["path_long_1"] == pytest.approx(r["long"], abs=1e-12)
    if frame == "physical":
        model.frame = "learned"
        with torch.no_grad():
            d, _ = fo.derivative(model, q["x"])
            torch.testing.assert_close(d, raw["field"], atol=2e-6, rtol=0)


def test_history_sliding():
    q = fo.queries(43991, "two", "quarter", 8)
    torch.manual_seed(43991)
    model = Predictor(task(), 16, "liquid").double().eval()
    with torch.no_grad():
        plain, window = (fo.rollout(model, q["x"], q["steps16"], history=h) for h in (False, True))
    torch.testing.assert_close(plain[0], window[0])
    assert (plain[-1] - window[-1]).abs().max() > 1e-6
