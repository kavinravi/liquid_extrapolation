import mpmath as mp
import numpy as np
import pytest
from scripts.read_rescore import close_error


def reference(u, v, s, t):
    with mp.workdps(75):
        h, d = mp.mpf(s), mp.mpf(t)

        def wave(x):
            a = mp.mpf(x)
            z = a * (1 - mp.exp(1j * h * (mp.pi / 4 + mp.pi / 2 * a**2)))
            return z, mp.pi / 4 + mp.pi / 2 * abs(z) ** 2

        a, w = wave(u)
        b, f = wave(v)

        def moment(freq):
            if freq == 0:
                return 1
            return (mp.exp(2j * d * freq) - mp.exp(1j * d * freq)) / (1j * d * freq)

        def cross(a, w, b, f):
            return mp.re(a * b * moment(w + f) + a * mp.conj(b) * moment(w - f)) / 2

        return float(cross(a, w, a, w) + cross(b, f, b, f) - 2 * cross(a, w, b, f))


@pytest.mark.parametrize(
    "u,s,t,change",
    [
        (0.412, 0.859, 1, 1e-4),
        (-0.59, 1.8, 128, 1e-7),
        (0.53, 1.45, 16384, 1e-13),
        (-0.38, 1.4, 1, 1e-15),
        (0.416, 0.8, 16, 0),
    ],
)
def test_very_close_pulses(u, s, t, change):
    v = u + change
    np.testing.assert_allclose(close_error(u, v, s, t), reference(u, v, s, t), rtol=2e-12, atol=0)
