import numpy as np
import pytest

from pulses.systems import solve
from scripts.hidden_band import Band, hidden, simulate, sparse
from volume.diagnostics import kernel


@pytest.mark.parametrize("k", [4, 8, 16, 32, 64])
def test_blind_calibration(k):
    u, band = hidden(k)
    linear = Band(band.center, band.width, 0)
    np.testing.assert_array_equal(band.pulses(u), linear.pulses(u))
    r = band.center + band.width * np.linspace(-0.7, 0.7, 13)
    dt = band.width / 3
    end, mean = band.step(r, dt)
    want, area = solve(r, dt, band.field)
    np.testing.assert_allclose(end, want, atol=1e-11, rtol=0)
    np.testing.assert_allclose(mean, area, atol=1e-10, rtol=0)
    assert np.max(abs(band.field(r) - 2 * r)) > 1e-7


def test_sparse_and_witness():
    for n in [4, 40, 128]:
        v = np.random.default_rng(27).uniform(0.6, 1.4, n)
        dense = kernel(np.full((1, n), 1 / 32), v[None])[0]
        np.testing.assert_allclose(sparse(v, 1 / 32).toarray(), dense, atol=1e-12, rtol=0)
    row, d = simulate(hidden(4)[1], 128)
    assert row["rms_floor"] > 0
    assert (d["y1"] - d["y0"]).max() == pytest.approx(2 * row["max_floor"])
