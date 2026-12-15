import numpy as np
import pytest
from scipy.integrate import quad

from graded import Clock, amplitudes
from pulses import speeds
from pulses.systems import C, H, LAWS, solve, truth
from scripts.graded_scores import measure, ripple, system


def calibration(law, m, graded=True):
    u = amplitudes(m, graded=graded)
    x = np.zeros((len(u), 2, 3))
    x[:, 0, 0] = u
    x[..., 1:] = [1, H]
    return truth(x, law)


@pytest.mark.parametrize("graded", [True, False])
def test_exact_linear_and_zero(graded):
    clock = Clock(calibration("linear", 16, graded), H, C, graded=graded)
    t = np.array([0.0, 0.006, 0.2, H, 1, 4, 1000])
    r = np.array([-1.0, -0.35, 0.7, 0, 1, 0.1, -0.011])
    u, v = clock.step(r, t)
    np.testing.assert_allclose(u, r * np.exp(-2 * t), atol=1e-13, rtol=0)
    expected = -r * np.expm1(-2 * t) / np.where(t == 0, 1, 2 * t)
    np.testing.assert_allclose(v, np.where(t == 0, r, expected), atol=2e-13, rtol=0)
    zero = clock.step(0.0, 0.3)
    assert float(zero[0]) == float(zero[1]) == 0


@pytest.mark.parametrize("law", ["abs", "cubic", "skew"])
def test_inverse_time_and_area(law):
    net = Clock(calibration(law, 8), H, C)
    for x, t in ((0.71, 0.151), (-0.88, 0.9), (0.045, 0.76), (-0.004, 0.31)):
        end, mean = net.step(x, t)
        points = net.knots[::2]
        for moment, val in ((0, t), (1, t * mean)):
            expected, err = quad(
                lambda z: z**moment / net.field(z),
                end,
                x,
                points=points,
                epsabs=1e-13,
                epsrel=1e-13,
            )
            assert err < 1e-11
            assert float(val) == pytest.approx(expected, abs=1e-11)


@pytest.mark.parametrize("law", tuple(LAWS))
def test_held_grid_and_trajectory(law):
    g = np.random.default_rng(61)
    x = np.ones((4, 64, 3))
    x[:, :, 0] = g.uniform(-0.5, 0.5, (4, 64))
    x[:, :, 2] = g.uniform(0.01, 0.25, (4, 64))
    held = x.repeat(4, 1)
    held[:, :, 2] *= 0.25
    model = Clock(calibration(law, 16), H, C)
    base = speeds(model, x, C)
    finer = speeds(model, held, C).reshape(4, 64, 4).mean(2)
    np.testing.assert_allclose(base, finer, atol=2e-11, rtol=0)
    r = g.uniform(-1, 1, 100)
    end, mean = model.step(r, H)
    actual, target = solve(r, H, LAWS[law])
    np.testing.assert_allclose(end, actual, atol=7e-6, rtol=0)
    np.testing.assert_allclose(mean, target, atol=7e-6, rtol=0)


def test_domain_and_monotonicity():
    y = calibration("abs", 8)
    net = Clock(y, H, C)
    for pair in [(1.001, H), (np.nan, H), (0, -H), (0, np.inf)]:
        with pytest.raises(ValueError):
            net.step(*pair)
    y[1, 0] = 99
    for wrong in (y, y[:-1], np.zeros((7, 3)), y * np.nan):
        with pytest.raises(ValueError):
            Clock(wrong, H, C)


def test_rough_curvature_and_noisy_tables():
    grid = np.linspace(-1, 1, 32769)
    slope = np.diff(ripple(grid)) / np.diff(grid)
    assert slope.min() >= 2 and slope.max() <= 5
    assert abs(np.diff(slope)).max() * 16384 < 3
    x = np.ones((3, 5, 3))
    x[..., 0] = 0
    np.testing.assert_array_equal(system(x, "ripple"), np.ones((3, 5)))
    for m, n in ((2, 3), (8, 5), (32, 7)):
        model, data = measure("ripple", m, True, n, 0)
        assert abs(data["clean"] - data["observed"]).max() <= 10.0**(-n) + 1e-15
        assert np.all(model.field(grid) * grid >= 0)
