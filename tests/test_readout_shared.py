import numpy as np

from scripts import readout_shared as s
from test_readout_fit import quadrature


def test_shared_features_orthonormal_and_rank_loss():
    x = s.m.sites(19)
    p = s.real_features(x, 4)
    np.testing.assert_allclose(p.T @ p / len(p), np.eye(81), rtol=0, atol=8e-15)
    theta = np.array([0.4, 0.89, 0.0, 0.0, 0.0, 0.0])
    blind = quadrature((1, 0), theta, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    z, trace = s.solve(blind, 16)
    assert trace["rank"].max() == 25
    assert abs(z[..., 1]).max() < 1e-12
    np.testing.assert_allclose(z[..., 0], 0.4 / 32, rtol=0, atol=1e-10)


def test_shared_full_rank_translation_and_orthogonality():
    theta = np.array([0.4, 0.89, 0.0, 0.0, 0.0, 0.0])
    full = quadrature((1, 0), theta, [1.0, 0.0, 0.7, 0.6, 0.0, 0.0])
    z, trace = s.solve(full, 16)
    assert trace["rank"].min() == 50
    np.testing.assert_allclose(z, np.broadcast_to(theta[:2] / 32, z.shape), rtol=0, atol=1e-10)
    assert np.linalg.norm(trace["residual"][-1]) < 1e-7
    _, one = s.solve(full, 16, count=1)
    assert one["rank"][0] < 50
