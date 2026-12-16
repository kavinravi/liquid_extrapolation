"""Finite algebra checks for notes/unequal_durations.md. No asymptotic extrapolation."""

from fractions import Fraction as F
from itertools import product

import numpy as np
import pytest

from scripts import frequency_pilot as fp


def test_two_sign_lower_bound():
    for a, b, c, d in product((-2, -1, F(1, 3), F(1, 2), 1, 2), repeat=4):
        lhs = (c * a + d * b) ** 2 + F(1, 2) * (d * a + c * b) ** 2
        rhs = (c * c + 5 * d * d) * (a * a + b * b)
        assert lhs <= rhs
        assert rhs - lhs == (3 * d * a - c * b) ** 2 / 2 + 4 * d * d * b * b


def posterior(x, y, rho):
    """Enumerate polarities and unobserved signs, plus direct posterior updates."""
    paths = list(product((-1, 1), repeat=len(rho)))
    prior = []
    for path in paths:
        p = F(1, 2)
        for i in range(1, len(rho)):
            p *= (1 + path[i] * path[i - 1] * rho[i]) / 2
        prior.append(p)
    assert sum(prior) == 1
    true = ref = mass = 0
    for observed in paths:
        means = []
        weights = []
        for response in (x, y):
            posterior = []
            for path, p in zip(paths, prior, strict=True):
                for sign, s, z in zip(path, observed, response, strict=True):
                    p *= (1 + sign * s * z) / 2
                posterior.append(p)
            weights.append(sum(posterior))
            means.append(
                sum(w * t[-1] for w, t in zip(posterior, paths, strict=True)) / weights[-1]
            )
        u = v = 0
        for s, r, i, j in zip(observed, rho, x, y, strict=True):
            c, d = 1 + r * r * u * v * i * j, r * (u * i + v * j)
            a, b = r * (u - v) * (1 - i * j), (i - j) * (1 - r * r * u * v)
            u, v = (r * u + s * i) / (1 + r * u * s * i), (r * v + s * j) / (1 + r * v * s * j)
            assert u - v == (a + s * b) / (c + s * d)
        assert [u, v] == means
        true += weights[0] * (u - v) ** 2
        mass += weights[0]
        ref += (u - v) ** 2 / len(paths)
    assert mass == 1
    return true, ref


@pytest.mark.parametrize("move", range(4))
def test_terminal_error_for_one_changed_reading(move):
    steps = [1, 8, 4, 2]
    rho = [F(15, 16) ** k for k in steps]
    x = [F(1, 8), -F(1, 3), F(1, 5), F(1, 10)]
    y = list(x)
    y[move] = -y[move]
    risk, ref = posterior(x, y, rho)
    energy = (2 * x[move]) ** 2
    assert 0 < risk <= 2 * energy
    assert F(8, 10) * ref < risk < 2 * ref
    # If all other readings are uninformative only the remaining elapsed time matters.
    x = [v if i == move else F(0) for i, v in enumerate(x)]
    y = [-v for v in x]
    exact = energy * F(15, 16) ** (2 * sum(steps[move + 1 :]))
    assert posterior(x, y, rho) == (exact, exact)


def test_time_weighted_energy_and_blind_intervals():
    # One half of the horizon in 16 readings, the other half in 2,048.
    h = np.array([1 / 32] * 16 + [1 / 4096] * 2048)
    z = np.log(h * 16) / np.log(4.0)
    assert h.sum() == 1 and h.size == 2064
    eta = np.array([0.16, 0.02])
    u = np.full_like(h, 0.92)
    a = fp.response(u, z, 0, eta)
    for j in (1, 2):
        b = fp.response(u, z, j, eta)
        hscore = h @ (np.sin(np.pi * j * z) ** 2)
        np.testing.assert_allclose(hscore, 0.5 if j == 1 else 0, atol=1e-24)
        np.testing.assert_array_equal(a[16:], b[16:])
        if j == 2:
            np.testing.assert_array_equal(a, b)
        else:
            assert np.sum((a - b) ** 2) > 1e-6
