"""Independent integral limits, control causality and held trajectories."""

import numpy as np
import pytest
import torch

from flux.cells import moving_fraction, project, response, ramp
from flux.sensor import integrate
from flux import data
from scripts import flux_controls as ref


def test_ambiguous_current_strip():
    a = torch.tensor([[0.0, 1.0], [-1.0, 1.0]], dtype=torch.double).unsqueeze(-1)
    b = a + 2
    p = project(a, b)
    assert torch.equal(p[0], p[1])
    g = torch.ones_like(a[:, :1])
    z = response(p, g, moving_fraction(p, a, b))
    gap = float(z[0, -1] - z[1, -1])
    assert gap == pytest.approx((1 - np.exp(-0.5)) ** 2)
    hold = response(p, g)
    assert torch.equal(hold[0], hold[1])


def test_unseen_contact_limit():
    rate = torch.tensor([[0.25], [4.0]], dtype=torch.double)
    free = torch.ones_like(rate) * 0.73
    s = 1.2
    dt = torch.tensor([0.5 * s, 0.5 * s, 0.8], dtype=torch.double)[
        None, :, None
    ].expand(2, 3, 1)
    initial = torch.zeros_like(rate)
    _, z = integrate(dt / s, dt, initial, initial, free, rate)
    torch.testing.assert_close(z[0, :2], z[1, :2], rtol=0, atol=1e-14)
    end = 1 - (1 - ramp(free * s)) * torch.exp(-rate * 0.8)
    torch.testing.assert_close(z[:, -1], end, rtol=0, atol=1e-14)
    assert abs(z[0, -1] - z[1, -1]) > 0.4


def test_straight_path_exact_in_all_three_banks():
    b = np.array(
        [
            [0.0, 0.025, 0.031, -0.006, -0.006, 0.12],
            [-0.1, 0.03, -0.04, -0.11, -0.07, -0.08],
        ]
    )
    t = np.array([[1.0, 3.0, 2.0, 8.0, 7.0, 11.0], [1.0, 8.0, 3.0, 2.0, 1.0, 2.0]])
    midpoint = (b[:, 1:] + b[:, :-1]) / 2
    refined = np.c_[b[:, 0], np.stack((midpoint, b[:, 1:]), 2).reshape(len(b), -1)]
    dt = np.c_[t[:, 0], np.repeat(t[:, 1:] / 2, 2, axis=1)]
    out = ref.operators(b, t)
    np.testing.assert_allclose(out, ref.operators(refined, dt)[:, ::2], atol=1e-12)
    np.testing.assert_allclose(out[:, 1, 0], 1)
    assert out[0, -1, -1] > 0


def test_control_prefix_and_reset():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(9157)
    b = rng.normal(0, 0.001, size=(36, 1000)).cumsum(1).astype("f")
    rows = data.Records(
        np.arange(36),
        np.full(36, 80),
        np.tile([25, 70, 50], 12),
        b,
        90 * b,
        np.arange(36),
    )
    w = data.ordinary(rows, "dense", seed=13, size=384)
    x, y = data.encode(rows, w, data.scales(rows, "dense"))
    p, t = ref.fit(x, y)
    assert p["boost_loss"].shape == (150,)
    test, _ = data.encode(
        rows, data.ordinary(rows, "dense"), data.scales(rows, "dense"), coarse=True
    )
    assert not set(w.row).intersection(rows.rows("dense", False))
    pred = ref.predict(test, p, t)
    verify = ref.predict(test[::-1, :7], p, t)
    assert tuple(pred) == ref.CONTROLS
    for k, v in pred.items():
        np.testing.assert_allclose(v[:, :7], verify[k][::-1], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(pred["tangent"], pred["slope"], atol=3e-6)
