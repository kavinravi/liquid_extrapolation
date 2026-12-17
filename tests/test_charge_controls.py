"""The exact controls use measured transitions and the same starting state."""

import numpy as np
import pytest

from capacitance.data import profile, probes, pulses, episode, program
from scripts.charge_controls import controls, design, identify
from scripts.charge_measure import check, limits


@pytest.mark.parametrize("family", ["curve", "ridge", "flat"])
def test_identification(family):
    rng = np.random.default_rng(884)
    n = 32
    p = profile(rng, n, family)
    cal = probes(rng, p)
    d = cal.astype(float)
    a = design(d)
    assert a.min() >= 0
    np.testing.assert_allclose(np.einsum("ijk,ik->ij", a, p), d[:, :, 5], atol=6e-7)
    q = identify(d)
    assert q.min() > 0
    np.testing.assert_allclose(q, p, atol=2e-4)
    x, y = episode(p, cal, program(rng, n, 8))
    results = dict(controls(x))
    assert len(results) == 8
    for v in results.values():
        assert v.shape == (n, 8)
        assert np.all((v >= 0) & (v <= 1))
    np.testing.assert_allclose(results["cubic"], y[:, 8:, 0], atol=2e-5)


def test_one_rate():
    n = 19
    rng = np.random.default_rng(43)
    p = profile(rng, n)
    cal = probes(rng, p)
    x, y = episode(np.tile(p, (8, 1)), np.tile(cal, (8, 1, 1)), pulses(n))
    t = y[:, -1, 0].numpy()
    floor, wide = limits(x, t)
    assert (wide <= floor + 1e-12).all() and wide.max() > 1e-5
    assert floor.shape == (2, n)
    for label, v in controls(x):
        _, cross = check(v[:, -1], t, floor, True)
        if label.endswith("smooth") or label.startswith("constant"):
            assert not cross.any()
        if label == "cubic":
            assert cross.all()
            assert check(v[:, -1], t, wide, True)[1].any()
    assert not check(t, t, floor, False)[1].any()
    assert check(t, t, floor, True)[1].all()
    bad = x.clone()
    bad[1, 0, 2] += 0.01
    with pytest.raises(ValueError):
        limits(bad, t)
