import numpy as np
import pytest
from scipy.integrate import quad

from scripts.curves_bumps import TAU, Profile, bump


@pytest.mark.parametrize("cells,order", [(8, 2), (37, 2), (64, 3), (256, 4)])
def test_speed_closure_and_hidden_directions(cells, order):
    p = Profile(cells, order)
    rng = np.random.default_rng(741)
    w = rng.uniform(0, TAU, cells)

    def density(t):
        b, db = bump(t)
        t2 = db**2 / (1 - (b / (p.u * p.cells)) ** 2)
        return (p.u**2 - t2) / (p.a * (np.sqrt(1 - t2 * (p.epsilon * cells) ** 2) + p.a))

    assert abs(quad(density, 0, TAU, epsabs=1e-13)[0]) < 3e-14
    x = np.r_[np.arange(cells + 1) * TAU / cells, rng.uniform(-10, 10, 2048)]
    v = p.field(x, w)
    d = p.field(x, w, True)
    for r in (v, d):
        np.testing.assert_allclose(np.linalg.norm(r, axis=1), 1, atol=2e-15, rtol=0)
    np.testing.assert_allclose((v * d).sum(1), 0, atol=2e-15)
    h = 2e-6
    np.testing.assert_allclose((p.field(x + h, w) - p.field(x - h, w)) / (2 * h), d, atol=2e-9)
    assert (
        np.linalg.norm(
            d - np.stack((np.cos(x), -np.sin(x), x * 0, x * 0, x * 0), axis=-1), axis=1
        ).max()
        < p.epsilon * cells
    )
    u = TAU * (np.arange(cells) + 0.5) / cells
    moved = w.copy()
    moved[3] += np.pi
    change = np.linalg.norm(p.field(u, w) - p.field(u, moved), axis=1)
    np.testing.assert_allclose(change, (np.arange(cells) == 3) * 2 * p.epsilon / np.e, atol=1e-22)
