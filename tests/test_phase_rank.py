import numpy as np
import pytest

from scripts.phase_rank import (
    controls,
    digits,
    grid,
    lower,
    interpolate,
    continuous,
    continuum_lower,
)
from phase import SLOPE, simulate


@pytest.mark.parametrize("m", [6, 12, 32, 50])
def test_grid_and_uniform_bounds(m):
    e, t, y = grid(m)
    measured = simulate(controls(e[:, None], t).reshape(-1, 3, 2), "spin").reshape(m, len(t), 3)
    np.testing.assert_allclose(
        measured[:, :, 1], np.broadcast_to(np.sqrt(e)[:, None], y.shape), atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(measured[:, :, 2], y, atol=1e-12, rtol=0)
    d = np.linalg.svd(y, compute_uv=False)
    for rank in range(m + 1):
        assert lower(m, rank) == pytest.approx(np.linalg.norm(d[rank:]) / np.sqrt(y.size))
    cont = continuous(4 * m, 120)
    for r in (0, m // 2, m):
        assert np.sqrt(cont[r:].sum()) + 1e-10 >= continuum_lower(4 * m, r)
    for p in range(1, 5):
        width, q = digits(np.arange(m), t, m, p, SLOPE / (2 * m))
        assert width == 2 * p * int(np.ceil(m ** (1 / p)))
        np.testing.assert_allclose(np.sqrt(e[:, None]) * q, y, rtol=0, atol=2e-13)
        _, z = interpolate(e, t, m + 1, p)
        np.testing.assert_allclose(z, y, rtol=0, atol=2e-13)


def test_even_grid_required():
    with pytest.raises(ValueError):
        grid(9)
