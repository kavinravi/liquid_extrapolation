import numpy as np
import pytest
import torch

import readouts as r
from scripts import readout_map as m, planar_weights as p


def test_assigned_velocity_and_orientation():
    rng = np.random.default_rng(752)
    grid = rng.normal(size=(16, 16, 2)) * 0.1
    a = m.grid.spectral(grid, 2)
    b = m.grid.spectral(grid[..., ::-1], 2)
    beta = np.stack((a, b))
    net = p.assign(beta, "euler", torch.float64)
    x = r.generate(82, "id", 24).astype(float)
    first = net.states(torch.from_numpy(x))[:, 0].detach().numpy()
    for j in (0, 1):
        mask = x[:, 0, 2] == j
        z = x[mask, 0, :2]
        expected = z + x[mask, 0, 4:] * m.evaluate(z, beta[j])
        np.testing.assert_allclose(first[mask], expected, rtol=0, atol=1e-15)
    beta[1, 0, 0, 0] = 0
    with pytest.raises(AssertionError):
        p.assign(beta, "field")


def test_recalibration_and_prediction():
    x = r.generate(838, "id", 256)
    drift, _, obs = r.system(288, "linear")
    v = np.zeros((2, 5, 5, 2), complex)
    v[:, 2, 2] = drift
    z, q = r.simulate(x, (drift, np.zeros((2, 2, 2)), obs))
    net, trace = p.estimate(v, "field", x, q)
    target, pred = p.predict(net, x)
    np.testing.assert_allclose(target, z, atol=1e-6, rtol=0)
    np.testing.assert_allclose(pred, q, atol=6e-6, rtol=0)
    np.testing.assert_allclose(trace["sensor"] * 2, obs, atol=1e-6, rtol=0)
