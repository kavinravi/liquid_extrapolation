import itertools
import json
from math import tau

import numpy as np
import pytest
from mpmath import mp
from scipy.integrate import solve_ivp

from scripts.shear_calibration import draw, tests as suffixes
from shears import frequency, commands, quadrature
from shears.calibration import TURN, wrap, score, variance, solve, observation, slips, designs


def test_ode_and_complex_composition():
    theta = np.array([0.539, 1.79])
    eta = np.array([1.8, -2.015])
    z = np.array([*np.exp(1j * theta), 0], complex)
    ref = z.copy()
    bits = [1, 1, 0, 1, 0, 0, 1, 0]
    for i, b in enumerate(bits):
        for transfer in (True, False):

            def rhs(t, a):
                y = -1 if transfer else a[1 - b] * np.exp(1j * eta[1 - b])
                v = np.zeros_like(a)
                v[b], v[2] = y * a[2], -np.conj(y) * a[b]
                return v

            sol = solve_ivp(rhs, [0, np.pi / 2], z, rtol=8e-14, atol=1e-14, method="DOP853")
            assert sol.success
            np.testing.assert_allclose((abs(sol.y) ** 2).sum(0), 2, rtol=0, atol=1e-10)
            z = sol.y[:, -1]
        ref[b] *= ref[1 - b] * np.exp(1j * eta[1 - b])
        np.testing.assert_allclose(z, ref, atol=1e-10, rtol=0)
        k = np.array(frequency(bits[: i + 1]))
        phase = k @ theta + (k - 1) @ eta
        assert abs(z[0] * z[1] - np.exp(1j * phase)) < 1e-10


def test_frequency_inverse_gram_and_words():
    words = list(itertools.product([0, 1], repeat=6))
    k = np.array([frequency(w) for w in words])
    assert all(commands(*row.tolist()) == word for row, word in zip(k, words, strict=True))
    assert len(set(map(tuple, k))) == len(k)
    grid = 2 * k.max() + 1
    x, y = np.indices((grid, grid))
    f = np.cos(tau / grid * (k @ np.stack([x.ravel(), y.ravel()])))
    np.testing.assert_allclose(f @ f.T / f.shape[1], 0.5 * np.eye(len(k)), atol=5e-15, rtol=0)
    for m, q in suffixes(np.array(words), {2, 3, 6}):
        for word, row in zip(words, q, strict=True):
            assert frequency(word[:m][::-1]) == tuple(row + 1)
            assert (np.array(row + 1) @ quadrature(*(row + 1))) % 4 == 3
    with pytest.raises(ValueError):
        commands(6, 8)
    with pytest.raises(ValueError):
        frequency([1, 2])


def test_noise_free_wrapping_and_quadrature():
    rng = np.random.default_rng(126)
    truth = (TURN // 2 + TURN // 7, -TURN // 4 + TURN // 9)
    for i, rows in enumerate(designs(110, rng)):
        obs = observation(rows, truth)
        for pair, (u, v) in zip(obs[:20], rows[:20], strict=True):
            for x, y in [(u, v), (v, u)]:
                a, b = quadrature(x + 1, y + 1)
                t = tau * ((x * truth[0] + y * truth[1]) % TURN / TURN)
                assert (
                    abs(np.cos(t + np.pi / 2 * ((x + 1) * a + (y + 1) * b)) - pair[int(x < y), 1])
                    < 1e-10
                )
        for direct in [False, True] if i == 0 else [False]:
            fit = solve(rows, obs, [1] * len(rows), direct=direct)
            assert not slips(fit, rows, truth).any()
            assert max(abs(wrap(a - b)) for a, b in zip(fit.eta, truth, strict=True)) / TURN < 1e-29
    assert wrap(TURN // 2) == -TURN // 2


def test_independent_linear_solve_and_variance():
    rng = np.random.default_rng(505)
    truth = (TURN // 3, TURN // 6)
    for rows in designs(7, rng):
        obs = observation(rows, truth) + 0.01 * rng.normal(size=(7, 2, 2))
        counts = rng.integers(4, 9, len(rows))
        fit = solve(rows, obs, counts)
        A = np.array([r for pair in rows for r in (pair, pair[::-1])])
        t = np.arctan2(obs[:, :, 1], obs[:, :, 0]).ravel() / tau
        lifted = t + np.rint(A @ np.array([1 / 3, 1 / 6]) - t)
        w = counts.repeat(2) ** 0.5
        expected = np.linalg.lstsq(w[:, None] * A, w * lifted, rcond=None)[0]
        np.testing.assert_allclose([x / TURN for x in fit.eta], expected, atol=1e-14, rtol=0)
        assert not slips(fit, rows, truth).any()
        q = np.array([[3.0, 2.0], [6.0, 7.0], [1.0, 0.0]])
        J = (A.T * counts.repeat(2)) @ A / 0.5**2
        np.testing.assert_allclose(
            variance(q, fit.info, 0.5), np.diag(q @ np.linalg.inv(J) @ q.T), rtol=1e-14
        )
        pred = score(q.astype(int).astype(object), fit, truth, 0.5)
        x = tau * np.arange(1000) / 1000
        for row, out in zip(q, pred, strict=True):
            delta = row @ (expected - [1 / 3, 1 / 6])
            assert (
                abs(out[-1] - np.mean((np.cos(x) - out[2] * np.cos(x + delta * tau)) ** 2)) < 1e-13
            )


def test_estimate_at_large_frequencies():
    truth = (TURN // 13, TURN // 3)
    rng = np.random.default_rng(400)
    rows = designs(480, rng)[0]
    obs = observation(rows, truth) + 0.05 * rng.normal(size=(480, 2, 2))
    fit = solve(rows, obs, [1] * 480, direct=True)
    u, v = rows[-1]
    with mp.workdps(400):
        expected = mp.lu_solve(mp.matrix([[u, v], [v, u]]), mp.matrix(list(fit.lifts[-1])))
        for z, d in zip(expected, fit.eta, strict=True):
            assert abs(z - d) <= 0.5
    assert not slips(fit, rows, truth).any()


def test_reproduction():
    a, b, c = draw(104, 0, [20], 16)
    x, y, z = draw(104, 0, [20], 16)
    assert a == x and b == y and len(a) == 11 and len(b) == 3
    assert a[0]["commands"] == sum((2 + 2 * j) * 4 * 22 for j in range(1, 21)) + 42 * 4 * 22 * 20
    for r in b:
        assert len(json.loads(r["estimate"])) == len(json.loads(r["info"])) == 2
    for k in c:
        np.testing.assert_array_equal(c[k], z[k])
