import numpy as np
import pytest
import torch

from scripts import orbit_bridge as bridge
from orbits import generate


@pytest.mark.parametrize("kind", ["moving", "plus", "minus", "two"])
def test_true_bridge(kind):
    x, t, y, r = bridge.queries(43991, kind)
    assert x.shape == y.shape == r.shape == (512, 2) and t[0] > 0 and t[-1] < 1
    assert np.array_equal(bridge.queries(43991, "moving")[0], x)
    if kind in ("plus", "minus"):
        assert not r.any()
    e = bridge.metric(y + 1, y, t)
    assert e["rmse"] == 1 and e["early"] > 8 and e["bin7"] == 1


def test_lookup_respects_period_and_time():
    rng = np.random.default_rng(43991)
    x = rng.random((128, 3)) + [0, 0, 1]
    y = rng.random((128, 2))
    q = rng.random((24, 3)) + [0, 0, 1]
    ref = bridge.Local(x, y)
    d = x[None] - q[:, None]
    d[:, :, :2] -= np.round(d[:, :, :2])
    idx = np.argsort((d**2).sum(2), axis=1)
    np.testing.assert_array_equal(ref(q, True), y[idx[:, 0]])
    for i, p in enumerate(ref(q)):
        use = idx[i, :16]
        fit = np.linalg.lstsq(np.column_stack([np.ones(16), d[i, use]]), y[use], rcond=None)[0][0]
        np.testing.assert_allclose(p, fit, atol=3e-9)
    train = generate(43991, "two", "spread", "train", 32, 8)
    (end, neg), other = bridge.memory(train)
    assert end.shape == (128, 2) and other[0].shape == (128, 3)
    assert np.all(other[0][:, -1] > 1)
    np.testing.assert_array_equal(bridge.Local(end, neg)(end, True), neg)


class ExactTranslation:
    def main(self, x, t):
        return t * x.new_tensor([0.2, -0.4])


def test_both_orders_and_timing_on_translation():
    x, t, _, _ = bridge.queries(43991, "moving", 16)
    rate = np.array([0.02, -0.04])
    r = -np.tile(rate, (len(t), 1))
    net = ExactTranslation()
    arrays = list(
        bridge.predictions(net, x, t, lambda x: r, r, r, r, {"before": 0.2, "nearest": 0.1})
    )
    assert len(arrays) == 8
    for name, p, seconds in arrays:
        np.testing.assert_allclose(p, (t[:, None] + (name == "shift")) * rate, atol=2e-15)
        assert seconds >= 0
    assert torch.is_grad_enabled()
