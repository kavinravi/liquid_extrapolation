from itertools import product

import numpy as np
import pytest
import torch

from aliasing import BASE, controls
from orders import draw, evolve
from scripts.modal import DURATIONS, from_words, rates, regress_five, rollout, spectral


def test_robust_unwrap_and_projection():
    speeds = np.linspace(-3.1, 3.1, 1025)
    perturb = np.stack((0.048 * np.sin(67 * speeds), 0.048 * np.cos(23 * speeds)))
    z = np.exp(DURATIONS[:, None] * (-0.03 + 1j * speeds) + 1j * perturb)
    fitted = rates(z, np.zeros(len(speeds), dtype=bool))
    delta = (DURATIONS @ perturb) / (DURATIONS @ DURATIONS)
    np.testing.assert_allclose(fitted.real, -0.03)
    np.testing.assert_allclose(np.exp(1j * fitted.imag), np.exp(1j * (speeds + delta)), atol=1e-12)
    with pytest.raises(ArithmeticError):
        rates(z * 0, np.zeros(len(speeds), dtype=bool))
    z1 = np.exp(1j * np.array([[0.05], [-0.05]]))
    assert abs(rates(z1, [False])[0].imag) > 0.1


def exact_maps(g, c):
    rank = len(g[0])
    w = np.tile(np.eye(rank + 1), (2, 2, 1, 1))
    for i, t in enumerate(DURATIONS):
        a = torch.matrix_exp(g * (t / 32))
        w[i, :, :rank, :rank] = a.numpy()
        w[i, :, :rank, -1] = (c - (a @ c.unsqueeze(-1)).squeeze(-1)).numpy()
    return w


@pytest.mark.parametrize("rank", [1, 3, 4, 6])
def test_common_clock_under_basis_change(rank):
    g, c = draw(rank, 8413)
    w = exact_maps(g, c)
    q = np.eye(rank + 1)
    q[:rank, :rank] += np.random.default_rng(7).normal(size=(rank, rank)) * 0.16
    ticks = np.arange(145)
    maps, meta = spectral(np.linalg.inv(q) @ w @ q, ticks)
    assert max(m["fit_error"] for m in meta) < 1e-10 and meta[1]["fast"] == (2 if rank > 1 else 0)
    drive, mode, d = controls(15, 3383)
    t = torch.randint(0, len(ticks), d.shape, generator=torch.Generator().manual_seed(807))
    x = torch.stack((drive, mode, t * BASE / 32), -1)
    y = evolve(g, c, x).numpy()
    np.testing.assert_allclose(rollout(maps, ticks, q[0, :rank], x), y, rtol=1e-8, atol=1e-10)
    if rank > 1:
        slow, _ = spectral(w, ticks, slow=True)
        assert np.abs(rollout(slow, ticks, np.eye(rank)[0], x) - y).max() > 0.05
    with pytest.raises(ValueError):
        rollout(maps[:2], ticks[:2], q[0, :rank], x)


def test_first_five_labels_suffice_for_six_states():
    words = torch.tensor(list(product(range(4), repeat=5))).repeat_interleave(5, 0)
    x = torch.stack(
        (
            torch.eye(5, dtype=torch.double).repeat(4**5, 1),
            words % 2,
            (31 + 2 * (words // 2)) * BASE / 32,
        ),
        -1,
    )
    g, c = draw(6, 1799)
    labels = evolve(g, c, x)
    moments = regress_five(x, labels)
    assert len(moments) == 1364
    w, read, s = from_words(moments, 6)
    assert s[6] < 1e-12 * s[0]
    ticks = np.arange(65)
    maps, _ = spectral(w, ticks)
    drive, mode, d = controls(12, 1033)
    mixed = torch.stack((drive, mode, BASE * (d + 0.5)), -1)
    np.testing.assert_allclose(
        rollout(maps, ticks, read, mixed), evolve(g, c, mixed).numpy(), atol=1e-8
    )
    with pytest.raises(ArithmeticError):
        regress_five(x[:16], labels[:16])
    with pytest.raises(ValueError):
        regress_five(mixed, evolve(g, c, mixed))
