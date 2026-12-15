import numpy as np
import pytest

from conditional import installed
from harness import TASKS
from scripts.conditional_reference import enclosing, forecast, posterior, score, terminal
from settings import simulate


def test_ambiguity():
    center, radius = enclosing([[0, 0], [1, 0], [0.5, 0.3]])
    np.testing.assert_array_equal(center, [0.5, 0])
    assert radius == pytest.approx(0.5 / np.sqrt(2))
    center, radius = enclosing(np.eye(3))
    np.testing.assert_allclose(center, 1 / 3)
    assert radius == pytest.approx(np.sqrt(2) / 3)
    assert enclosing([[2], [2], [2]])[1] == 0


def test_sensor():
    z, p = posterior([-0.815, 0.815, 0.95], 64)
    assert np.all((abs(z) >= 0.68) & (abs(z) <= 0.95))
    np.testing.assert_allclose((z * p).sum(1), [-0.815, 0.815, 0.95 - 0.0075 * np.sqrt(2 / np.pi)])
    with pytest.raises(ValueError):
        posterior([0.1], 64)


def test_quadrature_and_simulator():
    with installed():
        bank = TASKS["conditional_open"].batches(5, 24)
        x = bank["joint"][0].numpy()
        c = np.linspace(-0.91, 0.91, len(x))
        np.testing.assert_allclose(
            terminal(x, c[:, None], "open")[:, 0], simulate(x, c, "open")[:, -1], atol=1e-13, rtol=0
        )
        for a, b in zip(forecast(x, "open", 96), forecast(x, "open", 128), strict=True):
            np.testing.assert_allclose(a, b, atol=1e-13, rtol=0)
        for t in ("conditional_level", "conditional_tilt", "conditional_notch"):
            b = TASKS[t].batches(2, 6)
            _, r = score(t, 2, b)
            assert all(d["conditional"] > 0 for d in r)
