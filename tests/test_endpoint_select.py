import numpy as np

from scripts import endpoint_select as s


def test_piecewise_linear_lift_density_and_coefficients():
    rng = np.random.default_rng(235)
    n = s.p.PROBES
    delta = 0.8 + 0.005 * rng.normal(size=n)
    edge, clipped = s.adjust(delta)
    assert 0 < clipped < 1 and np.min(np.diff(edge)) > 0
    query = np.linspace(-1.7, 2.4, 431)
    inverse, rho = s.pullback(query, edge)
    x = np.arange(n + 1) / n
    pos = np.floor(inverse)
    np.testing.assert_allclose(pos + np.interp(inverse - pos, x, edge), query, atol=1e-14)
    assert np.min(rho) > 0
    u = edge[:-1] - x[:-1]
    assert np.isclose(u.mean(), delta.mean())
    grid = np.arange(2**18) / 2**18
    approx = np.interp(grid, x, edge) - grid
    np.testing.assert_allclose(np.fft.rfft(approx, norm="forward")[:33], s.known(u, 32), atol=3e-10)


def test_fourier_validation_direct_and_unequal_pairs():
    rng = np.random.default_rng(99)
    m = s.SIZES[0]
    t = 0.25
    x = rng.random(s.SIZES[-1])
    r = 1 + rng.random(len(x))
    y = 0.22 * r + 0.07 * rng.normal(size=len(x))
    trial = np.sin(s.p.START * np.pi * 2) * 0.04 + 0.08
    b = 0.188
    prop, clip, sums, diag, scores = s.score(trial, x, r, y, b, t)
    np.testing.assert_allclose(prop, trial, atol=1e-14)
    assert not clip
    u, d = s.pullback(x[:m], s.adjust(prop)[0])
    z = x[:m]
    r = r[:m]
    k = s.cutoff(m, t)
    freq = np.arange(-k, k + 1)
    M = (s.p.window(r) * d)[:, None] * np.exp(-2j * np.pi * u[:, None] * freq)
    M -= s.p.window(r - t)[:, None] * np.exp(-2j * np.pi * z[:, None] * freq)
    exact = s.known(trial, k)
    a = np.r_[exact[:0:-1].conj(), exact]
    a[k] -= t * b
    W = M * (y[:m] - b * r)[:, None]
    np.testing.assert_allclose(sums[0, 1, : k + 1], W[:, k:].sum(0), atol=2e-13)
    np.testing.assert_allclose(diag[0, 1, : k + 1], (np.abs(W[:, k:]) ** 2).sum(0), atol=2e-13)
    G = (W + a) @ (W + a).conj().T
    np.testing.assert_allclose(
        scores[0, 0, :3],
        [G.mean().real, G[~np.eye(m, dtype=bool)].mean().real, G[: m // 2, m // 2 :].mean().real],
        atol=1e-14,
    )
    assert s.cutoff(s.SIZES[-1], 0.5) * 4 == s.MAX_K


def test_constant_drift_control_eliminates_all_sampling_error():
    rng = np.random.default_rng(234)
    x = rng.random(s.SIZES[-1])
    r = 1 + rng.random(len(x))
    b = 0.22
    d = np.full(s.p.PROBES, 0.11)
    selected = s.choose(np.stack([d - 0.025, d, d + 0.03]), x, r, b * r, b, 0.5)
    np.testing.assert_allclose(selected["scores"][1, :, :, :3], 0.0, atol=1e-26)
    np.testing.assert_array_equal(selected["choice"][:, :, :3], 1)
