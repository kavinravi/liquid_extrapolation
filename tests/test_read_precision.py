import numpy as np
from scipy.integrate import quad

from scripts.read_precision import TIMES, difference, posterior, quantized, release, sample, values


def test_conditional_uniform():
    # At y=.5 with b=.1 the positive interval stays interior for every distractor.
    rng = np.random.default_rng(2744)
    z, n = posterior(rng, np.full(30000, 0.50), np.full((30000, 1), 0.1))
    assert np.all(n == 1)
    v = (0.5 - z) / 0.1
    assert abs(v.mean()) < 0.01 and abs(np.mean(v > 0) - 0.5) < 0.01
    assert np.all((abs(v) > 0.35) & (abs(v) < 0.6))
    # At total=.34 only a negative distractor is possible.
    z, n = posterior(rng, np.full(10000, 0.34), np.full((10000, 1), 0.1))
    assert np.all((z > 0.375) & (z < 0.4)) and abs(n.mean() - 2) < 0.05


def test_wave_integral_and_derivative():
    u = np.array([0.35, -0.58, 0.46])
    s = np.array([1.1, 1.8, 0.87])
    z, f, g = release(u, s)
    numerical = (release(u + 1e-6, s)[1] - release(u - 1e-6, s)[1]) / (2e-6)
    np.testing.assert_allclose(numerical, g, atol=1e-8, rtol=0)
    v, r, _ = release(0.97 * u, s)
    d = difference(z, f, v, r)
    for k in (0, 5, 7):
        t = TIMES[k]
        for i in range(len(u)):
            expected = (
                quad(
                    lambda x: (
                        (z[i] * np.exp(1j * x * f[i]) - v[i] * np.exp(1j * x * r[i])).real ** 2
                    ),
                    t,
                    2 * t,
                    epsabs=1e-10,
                    limit=1000,
                )[0]
                / t
            )
            np.testing.assert_allclose(d[k, i], expected, rtol=0, atol=2e-12)


def test_bins():
    rng = np.random.default_rng(123213)
    u = np.r_[0.35, 0.6, -0.35, -0.6, values(rng, 4096)]
    for b in range(2, 17, 2):
        c, v = quantized(rng, u, b)
        assert np.all((c >= 0) & (c < 2**b))
        assert abs(u - v).max() <= 0.5 / 2**b
        assert np.array_equal(c, quantized(rng, v, b)[0])


def test_calibration_and_grid():
    arrays = {}
    rows = list(sample(93, 256, {}, arrays))
    assert len(rows) == 16 * len(TIMES)
    for j in range(0, 15, 2):
        p = arrays[f"head_{j}_weights"]
        assert p[0] > max(p[1:]) > 0
        assert abs(p.sum() - 1) < 1e-14
        np.testing.assert_allclose(arrays[f"head_{j}_ideal"], arrays["x"][:, 0], atol=1e-15, rtol=0)
        assert arrays[f"head_{j}_endpoint"].max() < 1e-8
        assert arrays[f"head_{j}_bound"].max() < 1e-8
        assert arrays[f"head_{j}_bayes"].min() >= 0
    assert np.array_equal(arrays["head_0_critical"][0], arrays["head_14_critical"][14])
