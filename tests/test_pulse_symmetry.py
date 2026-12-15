from itertools import combinations

import mpmath as mp
import numpy as np
import pytest

from interference import simulate
from scripts.pulse_symmetry import MODES, design, exact_gap, measure, parameters, solve, signal


@pytest.mark.parametrize("k", (6, 10))
@pytest.mark.parametrize("e", (0.125, 0.04, 0.001))
def test_sign_equivalence(k, e):
    a, b = zip(*combinations(range(k), 2), strict=True)
    x = np.zeros((len(a), k + 1, 6))
    x[:, 0, 1] = 1
    x[:, -1, 3] = 1
    x[..., 4:] = 1
    x[np.arange(len(x)), a, 5] = x[np.arange(len(x)), b, 5] = 2 * np.arccos(e) / np.pi
    beta = np.array([-0.25, 0.5, 0])
    for angle in np.linspace(-2.0, 2.0, 17):
        x[:, 0, 0] = angle
        for start in (0, 1):
            z = x.copy()
            if start:
                z[..., 3] = 1 - z[..., 3]
                z[:, :, :2] = x[:, :, 1::-1]
            y0 = simulate(z, (beta, 0))[0]
            y1 = simulate(z, (-beta, 0))[0]
            np.testing.assert_allclose(y0, y1, atol=1.0e-13, rtol=0)


def direct(d1, d2, b, gamma, s):
    # Complex propagation, in radians. Opposing pulses in first and last place.
    z, v, w = mp.expj(-mp.pi / 4), mp.j, 0
    for d in (d1, 0, 0, 0, 0, d2):
        a = mp.pi / 2 - d
        z, w = mp.sin(a) * v * z - mp.cos(a) * w, mp.cos(a) * z + mp.sin(a) * v.conjugate() * w
    q = mp.sin(d1) ** 2 * mp.cos(d2) ** 2 + mp.cos(d1) ** 2 * mp.sin(d2) ** 2
    g = 1 - s / 2 * (abs(z) ** 2 - 1) - s * q - gamma * mp.sin(d2) ** 2
    arg = (mp.pi / 2 - b) * g * abs(z)
    u = -mp.cos(arg) * w + mp.sin(arg) * z * v / abs(z)
    return (u * z).real


@pytest.mark.parametrize("j", range(3, 33))
def test_high_accuracy(j):
    with mp.workdps(130):
        e = mp.mpf(2) ** -j
        d = mp.asin(e)
        for delta, b, gamma in (
            (0, 0, 0),
            (0, 0, 0.25),
            (0, mp.pi / 4, 0.25),
            (0, mp.pi / 4, 0),
            (0, e, 0),
            (0, e**2, 0),
            (d, 0, 0),
            (e**2, 0, 0),
            (e**3, 0, 0),
        ):
            t = d - delta / 2
            difference = direct(d, t, b, gamma, -0.5) - direct(d, t, b, gamma, 0.5)
            assert abs(difference - exact_gap(d, t, b, gamma)) < mp.mpf("1.e-116")


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("j", (4, 6, 8, 10, 12))
def test_noiseless_inverse(j, mode):
    beta, _ = parameters(np.random.default_rng(19999))
    e = 2.0**-j
    if mode == "blind":
        beta[:, 2] = 0
    y = measure(e, mode, beta)
    fitted = solve(e, mode, y)
    if mode == "blind":
        np.testing.assert_allclose(y[::2], y[1::2], rtol=0, atol=1.0e-16)
        beta = beta[::2]
        fitted = fitted[::2]
    np.testing.assert_allclose(fitted, beta, rtol=0, atol=1.0e-9)
    matrix, h = design(e, mode)
    z = np.linspace(-1, 1, 201)[:, None] * matrix.sum(1)
    if mode == "mid":
        values = signal(h, np.pi / 4, z)
    elif mode == "near":
        values = signal(h, 0, z) - signal(h, e * e, z)
    else:
        values = signal(h[:2], 0, z[:, :2])
    diff = np.diff(values, axis=0)
    assert (diff * diff[:1] > 0).all()
