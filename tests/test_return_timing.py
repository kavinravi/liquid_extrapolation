import mpmath as mp
import numpy as np
from scipy.integrate import solve_ivp

from scripts.return_timing import invert, required, shift, signal


def test_counts_and_inversion():
    with mp.workdps(160):
        for d in (1, 2, 3):
            for j in (1, 3, 9, 14):
                for middle in (False, True):
                    e = mp.mpf(2) ** -j
                    r = mp.sqrt(1 - e**2)
                    a = mp.pi * r / (4 if middle else 2)
                    b = a * (1 + (-(e**2)) ** d)
                    gap = (
                        2
                        * r
                        * mp.sin((b - a) / 2)
                        * (mp.cos((a + b) / 2) + e * mp.sin((a + b) / 2))
                    )
                    g, n = required(d, j, middle)
                    assert float(gap) == g
                    assert mp.ncdf(10 * mp.sqrt(n) * abs(gap)) >= mp.mpf(".9")
                    assert mp.ncdf(10 * mp.sqrt(n - 1) * abs(gap)) < mp.mpf(".9")
                    params = signal(d, j, middle)
                    x = np.linspace(0, 1, 100)
                    np.testing.assert_allclose(
                        invert(params, shift(params, x)), x, atol=1e-13, rtol=0
                    )
                    np.testing.assert_allclose(
                        invert(params, g * np.array([-1, 2])), [0, 1], atol=1e-11, rtol=0
                    )
                    for t in (0.125, 0.75, 1.0):
                        y = a * (1 + t * (-(e**2)) ** d)
                        ref = r * (mp.sin(y) - mp.sin(a) - e * (mp.cos(y) - mp.cos(a)))
                        np.testing.assert_allclose(shift(params, t), float(ref), rtol=1e-11, atol=0)


def test_independent_returns():
    def advance(d, x, j, middle):
        z, v, w = 1.0, 1.0, 0.0

        def rotate(a, w, rate, dt):
            return solve_ivp(
                lambda _, p: [rate * p[1], -rate * p[0]],
                (0, dt),
                (a, w),
                rtol=1e-12,
                atol=1e-14,
                method="DOP853",
            ).y[:, -1]

        for i, dt in enumerate([np.arccos(2.0**-j), np.pi / (4 if middle else 2)]):
            z, w = rotate(z, w, -1, np.pi / 2)
            z, w = rotate(z, w, v * (1 + x * (v * v - 1) ** d), dt)
            z, v = v, z
        return z * v

    for d in (1, 2, 3):
        for j in (1, 2, 4):
            for middle in (False, True):
                pred = shift(signal(d, j, middle), 0.73)
                diff = advance(d, 0.73, j, middle) - advance(d, 0, j, middle)
                assert abs(pred - diff) < 3e-12
