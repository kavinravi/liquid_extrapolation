import numpy as np

from scripts import mixing_sensitivity as s


def test_single_wave_projection():
    d = np.array([0.2, 1.0, 3.0, 5.0, 4.0, 10.0])
    low, high, noise = s.risks(np.array([16]), np.array([1.0]), d)
    risk = np.maximum(0.0, 1 - d / 4) ** 2
    for x in (low, high):
        np.testing.assert_allclose(x, risk, atol=2e-14, rtol=0)
    np.testing.assert_allclose(noise, 1 - np.exp(-16 / d**2), atol=1e-15)


def test_dual_equals_explicit_coefficients():
    rng = np.random.default_rng(62235)
    coeff = rng.normal(size=64)
    coeff /= np.linalg.norm(coeff)
    t = np.arange(1, 65) ** 2
    for lam in (1e-5, 0.02, 0.3, 3):
        pred = coeff / (1 + lam * t)
        d = np.array([np.sqrt((t * pred**2).sum())])
        low, high, _ = s.risks(t, coeff**2, d)
        np.testing.assert_allclose(
            [low, high], np.full((2, 1), ((coeff - pred) ** 2).sum()), atol=2e-14, rtol=0
        )


def test_censored_bounds_cover_larger_reference():
    lo, hi, bins = s.rings(45)
    freq2 = np.arange(1, 46)[:, None] ** 2 + np.arange(46) ** 2
    assert np.all((lo[bins] <= freq2) & (freq2 <= hi[bins]))
    r = 6
    lo, hi, bins = s.rings(r)
    small = s.tail.w.start(r)
    large = s.tail.w.start(128)
    tiles = list(s.tail.tiles(128, 32))
    short = list(s.tail.tiles(r, 4))
    peak = 0.0
    for _ in range(6):
        peak += s.tail.step(small, short)[0].max()
        s.tail.step(large, tiles)
        power = 4 * np.bincount(bins.ravel(), weights=small[1:].ravel(), minlength=len(lo))
        upper_ref = 4 * large[1:].ravel()
        sq = (np.arange(1, 129)[:, None] ** 2 + np.arange(129) ** 2).ravel()
        d = np.array([0.25, 0.5, 1.0, 2.0, 4.0])
        lower, upper, gauss = s.risks(sq, upper_ref, d)
        rows = list(s.price(lo, hi, power, peak, 0, d))
        for i, q in enumerate(rows):
            assert q["floor"] <= lower[i] + 1e-12 and q["ceiling"] >= upper[i] - 1e-12
            assert q["noise_floor"] - 1e-12 <= gauss[i] <= q["noise_ceiling"] + 1e-12
