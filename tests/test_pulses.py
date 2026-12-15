import numpy as np
import pytest

from pulses import Piecewise, Quadratic, bounds, identify, speeds
from pulses.systems import C, H, LAWS, pulses, solve, truth
from scripts.pulse_scores import fit, histories, parametric, perturb, score
from volume import flux
from volume.diagnostics import kernel


@pytest.mark.parametrize("law", LAWS)
def test_pulses(law):
    k = 32
    measured = pulses(k, law)
    r, g, f, q = identify(measured, H, C, 2, 20)
    end, mean = solve(r, H, LAWS[law])
    np.testing.assert_allclose(f, mean, atol=2e-12, rtol=0)
    assert np.max(abs(q - (r - end))) < 0.001
    g_err = bounds(k, 0, H, C, 2, 20, 36, H)[0]
    assert np.max(abs(g - LAWS[law](r))) < g_err
    direct = Quadratic(r, f, q, H)
    y, m = direct.step(r, H)
    np.testing.assert_allclose(r - y, q)
    np.testing.assert_allclose(m, f, atol=1e-15)
    if law == "linear":
        np.testing.assert_allclose(g, 2 * r, atol=1e-11)


@pytest.mark.parametrize("law", LAWS)
def test_step_integral_and_time_subdivision(law):
    k = 8
    r, g, _, _ = identify(pulses(k, law), H, C, 2, 20)
    cell = Piecewise(g)
    probe = np.r_[r, np.random.default_rng(55).uniform(-1, 1, 30)]
    final, means = cell.step(probe, 1.234)
    z = probe.copy()
    area = 0
    for dt in [0.11, 0.203, 0.041, 0.28, 0.6]:
        z, mean = cell.step(z, dt)
        area += mean * dt
    np.testing.assert_allclose(final, z, atol=1e-13, rtol=0)
    np.testing.assert_allclose(means, area / 1.234, atol=1e-13, rtol=0)
    check, mean = solve(probe, 1.234, lambda v: np.interp(v, r, g))
    np.testing.assert_allclose(check, final, atol=2e-9, rtol=0)
    np.testing.assert_allclose(mean, means, atol=2e-9, rtol=0)
    assert np.all(final * probe >= 0) and np.all(abs(final) <= abs(means) + 1e-12)


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("eps", [0, 1e-6, 1e-4])
def test_estimator_bound(law, eps):
    gen = np.random.default_rng(732)
    x = np.ones((8, 96, 3))
    x[..., 0] = gen.uniform(-0.5, 0.5, x.shape[:2])
    t = x[..., 2] = np.full(x.shape[:2], 1 / 32)
    k = 128
    measured = pulses(k, law)
    measured += eps * gen.choice([-1, 1], measured.shape)
    r, g, _, _ = identify(measured, H, C, 2, 20)
    predicted = speeds(Piecewise(g), x, C)
    targets = truth(x, law)
    diff = kernel(t, predicted) - kernel(t, targets)
    dense = np.linspace(-1, 1, 3001)
    field, speed, flux = bounds(k, eps, H, C, 2, 20, 36, 1 / 32)
    assert np.max(abs(np.interp(dense, r, g) - LAWS[law](dense))) <= field
    assert np.max(abs(predicted - targets)) <= speed
    assert np.max(abs(diff).sum(-1)) <= flux
    assert np.min(np.diff(g)) >= 2 / k - 1e-14


def test_invalid_grid():
    with pytest.raises(ValueError):
        identify(np.ones((8, 2)), H, C, 2, 20)
    with pytest.raises(ValueError):
        Piecewise(np.array([-1, -0.5, 0, -0.5, 1]))
    with pytest.raises(ValueError):
        Piecewise(np.linspace(-1, 1, 9)).step(np.array([1.5]), 1)


def test_score_and_pulse_control():
    measured = pulses(16, "abs")
    control, trace = parametric(measured, "abs")
    assert control["success"] and control["calls"] == len(trace)
    assert control["calibration"] < 1e-9
    for draw in (0, 12):
        noise = perturb(measured.shape, 5, draw)
        assert np.max(abs(noise)) <= 1
        assert np.array_equal(perturb(measured.shape, 5, draw), noise)
    x = histories(8)
    model, _, _ = fit(measured)
    speed = speeds(model, x, C)
    y = flux(x, speed)
    target = speed, kernel(x[..., 2], speed), y
    metrics, _ = score(x, target, speed)
    assert metrics["worst"] == metrics["rmse"] == metrics["speed_peak"] == 0
