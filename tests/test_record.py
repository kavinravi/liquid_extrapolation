import numpy as np
import pytest

from graded import Clock
from pulses.systems import H, LAWS, solve
from scripts.graded_scores import ripple
from scripts.record_scores import affordable, record, simulator
from single_record import calibrate, design


@pytest.mark.parametrize("method", ["hold", "wash", "half", "coarse"])
def test_single_trajectory(method):
    decay = np.exp(-2 * H)

    def step(r):
        return r * decay, r * (1 - decay) / (2 * H)

    n = design(16, 0, method)[-1]
    log = record(step, np.zeros(n), 0.71, 16, 0, method)
    assert n == len(log["u"]) and np.max(abs(log["u"])) <= 1
    np.testing.assert_array_equal(log["observed"][:8], np.zeros(8))
    z = log["z"]
    u = log["u"]
    np.testing.assert_allclose(z[1:], u[:-1] + (z[:-1] - u[:-1]) * decay, atol=1e-14)
    saved = iter(zip(u, log["observed"], strict=True))

    def replay(drive):
        issued, result = next(saved)
        assert issued == drive
        return result

    repeated = calibrate(replay, 16, 0, method)
    np.testing.assert_array_equal(log["pairs"], repeated["pairs"])
    assert abs(log["gain"] - 0.71) < 1e-9
    model = Clock(log["pairs"], H, log["gain"])
    r = np.linspace(-1, 1, 257)
    np.testing.assert_allclose(model.step(r, H), step(r), atol=1e-9, rtol=0)


@pytest.mark.parametrize("field", [*LAWS.values(), ripple])
def test_simulated_means(field):
    step, err = simulator(field)
    assert err < 5e-11
    r = np.r_[-2, -0.001, -1e-7, 0, 1e-6, 0.1, 1.2, 2]
    np.testing.assert_allclose(step(r).T, solve(r, H, field), atol=5e-11, rtol=0)


def test_cost():
    for noise in (0, 1e-5):
        for m in (2, 16, 64):
            n = design(m, noise, "hold")[-1]
            for kind in ("half", "wash"):
                p = affordable(kind, n, noise)
                assert design(p, noise, kind)[-1] <= n < design(p + 1, noise, kind)[-1]
    with pytest.raises(ValueError):
        calibrate(lambda _: float("nan"), 2, 0)
