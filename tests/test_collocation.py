import numpy as np
import pytest

from collocation import rule, solve
from scripts.check_collocation import Q, check_scalar, check_trees


@pytest.mark.parametrize("t", [0.0, 0.125, 0.5, 1.0, 1.5, 2.0, 2.25, 3.5])
def test_distance_and_isometry(t):
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(2, 5))
    rot, _ = np.linalg.qr(rng.normal(size=(5, 5)))
    bias = rng.normal(size=(5,))
    for nonlinearity in [False, True]:

        def transition(z):
            value = z @ rot + bias
            return np.maximum(value, 0) if nonlinearity else value

        a, _, ba = solve(transition, x, t)
        b, _, bb = solve(transition, y, t)
        assert max(ba, bb) <= 1e-12
        diff = np.linalg.norm(a - b) - np.linalg.norm(x - y)
        assert diff < 1e-10
        if not nonlinearity:
            assert abs(diff) < 1e-10
        if t == int(t):
            expected = x
            for _ in range(int(t)):
                expected = transition(expected)
            np.testing.assert_allclose(a, expected, atol=1e-14)


def test_exact_noninteger_translation():
    for t in [0.25, 1.125, 2.25, 5.5]:
        value, n, _ = solve(lambda x: x + 1, 0.0, t)
        assert n > 1
        np.testing.assert_allclose(value, t, atol=1e-10, rtol=0)


def test_nonlinear_accuracy():
    def flow(z, h):
        return np.arcsinh(np.sinh(z) * np.exp(-h))

    for t in [0.5, 1.5, 2.5]:
        errors = []
        for h in [0.25, 0.125]:
            x, _, _ = solve(lambda z: flow(z, h), np.linspace(-2, 2, 32), t, tolerance=2e-13)
            errors.append(np.linalg.norm(x - flow(np.linspace(-2, 2, 32), t * h)))
        ratio = errors[0] / errors[1]
        assert abs(np.log2(ratio) - (2 * np.ceil(t) + 1)) < 0.2


def test_algebraic_identities():
    assert check_trees(3, Q(5, 2)) == [1, 1, 2, 4, 9, 20]
    for m in (1, 2, 3, 6):
        assert check_scalar(m, Q(m) - Q(2, 3))["gain"] < 1


def test_boundary_conditions():
    with pytest.raises(ValueError):
        rule(1)
    with pytest.raises(ArithmeticError):
        solve(lambda z: -z, 3, 0.5, iterations=1)
    with pytest.raises(ValueError):
        solve(lambda z: z, 3, -1)
    with pytest.raises(ValueError):
        solve(lambda z: np.inf * z, 2, 1)
    with pytest.raises(ValueError):
        solve(lambda z: z[:, None], 2, 0.5)
