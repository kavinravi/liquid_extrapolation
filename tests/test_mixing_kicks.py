import numpy as np

from scripts import mixing_kicks as k


def test_heat_risk_all_displacements():
    x = np.array([[0.0, 0.3, 0.2, 0.4, 0.6], [0.0, 0.2, 0.6, 0.3, 1.0]])
    drift, spread = 0.2, 0.7
    s = k.statistics(x, drift)
    scored = {(name, v): (lim, cost) for name, v, lim, cost in k.scores(4, spread, x, *s)}

    def retained(indices, c):
        d = np.exp(-(drift * np.asarray(indices) + c * spread * 2))
        return np.exp(-np.sum((d * np.exp(x[:, indices])) ** 2, axis=1))

    for j in (1, 2, 3):
        np.testing.assert_allclose(scored["middle", j / 4][1], 1 - retained([j], 0), atol=2e-15)
        np.testing.assert_allclose(scored["joint", j / 4][1], 1 - retained([j, 4], 0), atol=2e-15)
    assert scored["joint", 0.5][0] == 0.625
    for c in k.MARGINS:
        np.testing.assert_allclose(
            scored["series", c][1], 1 - retained(list(range(5)), c), atol=2e-15
        )
        np.testing.assert_allclose(scored["initial", c][1], 1 - retained([4], c), atol=2e-15)


def test_all_cuts_including_terminal_and_extremes():
    x = np.zeros((3, max(k.TIMES) + 1))
    x[1, 1:] = 1000.0
    data = dict(logr=x, cost=np.zeros((3, len(k.TIMES))))
    rows = list(k.assess(data, 0.1, 0.8))
    assert all(r["count"] == 3 for r in rows)
    keys = {(r["mode"], r["value"], r["t"]) for r in rows}
    assert (
        len(keys)
        == len(rows)
        == 31 * len(k.TIMES) + len(k.REFERENCE) * sum(t <= 96 for t in k.TIMES)
    )
    assert k.paths.tv(1 << 5000) < 1e-100


def test_terminal_convolution_matches_independent_fourier_sum():
    # One shear. The displacement at the terminal multiplies every signed mode equally.
    sigma0, sigma1 = 0.2, 0.7
    cdf, _ = k.paths.shifts(1)
    modes = np.arange(len(cdf))
    signal = 0.5 * (1 + np.diff(np.r_[0, cdf]) @ np.exp(-((sigma0 * modes) ** 2)))
    expect = signal * np.exp(-(sigma0**2) - sigma1**2)
    d = np.zeros((len(cdf) + 1, 2))
    d[1:, 1] = 0.5 * np.log1p(modes**2)
    *_, agg = k.statistics(d, np.log(sigma1 / sigma0))
    estimate = k.power(agg[:, 1] + np.log(sigma1))
    np.testing.assert_allclose(
        0.5 * (estimate[0] + np.diff(np.r_[0, cdf]) @ estimate[1:]), expect, atol=3e-15
    )
