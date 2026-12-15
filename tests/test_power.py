from unittest.mock import patch

import numpy as np
import pytest

from scripts import power
from scripts.bridges import exact, updates


def test_calibration():
    z = np.zeros((2, 2))
    for p in (0, 0.25, 0.5, 1):
        _, g, phat, logv, _ = power.calibrate(z, 4096, p, 0.035, 256)
        np.testing.assert_allclose(g, np.log(2))
        np.testing.assert_allclose(phat, p, atol=2e-14)
        np.testing.assert_allclose(np.exp(logv), 2 * 256 ** (0.5 - p))
    dz = np.eye(2) * 1e-5
    _, _, _, pos, var = power.calibrate(dz, 256, 0.5, 0.35, 4096)
    neg = power.calibrate(-dz, 256, 0.5, 0.35, 4096)[3]
    np.testing.assert_allclose(np.sum(((pos - neg) / 2e-5) ** 2), var, rtol=1e-7)
    with pytest.raises(ValueError):
        power.calibrate(z, 256, 0.5, 0, 4096)


def test_full_and_two_measurements():
    x = np.random.default_rng(730).normal(size=(256, 12))
    v = np.array([2, 20, 0.3])
    actual, grad = power.full(x, v[:, None])
    for row, g in zip(actual, v, strict=True):
        np.testing.assert_allclose(row, exact(x, 2, g * g)[0], atol=2e-14)
    up, down = [exact(x, 2, 4 * np.exp(z))[0] for z in (2e-5, -2e-5)]
    np.testing.assert_allclose(grad, (up - down) / 2e-5, atol=2e-8)
    store = {}
    out = power.measured(x, v, 32, "equal", store, "a")
    for i in (0, 2):
        sub = slice(4 * i, 4 * (i + 1))
        np.testing.assert_allclose(out[sub], updates(x[:, sub], 2, v[i] ** 2, 16)[0], atol=2e-13)
    for rule in ("recent", "equal"):
        out = power.measured(x, v, 32, rule, store, "b")
        for i, g in enumerate(v):
            sub = slice(4 * i, 4 * (i + 1))
            cuts = store["b_cuts"][i]
            state = np.full((2, 4), 0.5)
            signs = np.array([-1, 1])
            prod = np.outer(signs, signs)
            for j, (a, b) in enumerate(zip(cuts[:-1], cuts[1:], strict=True)):
                if b < 0:
                    break
                steps = 2 * np.arange(1, b - a + 1) / len(x)
                kernel = (
                    g
                    / np.sqrt(len(x))
                    * np.sinh(np.array([steps[-1] - steps, steps]))
                    / np.sinh(steps[-1])
                )
                np.testing.assert_allclose(
                    store["b_sums"][j, :, sub], kernel @ x[a:b, sub], atol=1e-12
                )
                path = signs[:, None, None] * kernel[0] + signs[None, :, None] * kernel[1]
                trans = (1 + prod * np.exp(-steps[-1])) / 2
                logp = path @ x[a:b, sub] - np.sum(path**2, axis=2, keepdims=True) / 2
                factor = np.exp(logp - logp.max(axis=(0, 1))) * trans[:, :, None]
                state = np.einsum("abr,ar->br", factor, state)
                state /= state.sum(axis=0)
            np.testing.assert_allclose(out[sub], state[1] - state[0], atol=1e-12)


def test_intervals():
    rng = np.random.default_rng(83)
    noise = rng.normal(size=(256, 8))
    u = rng.random(noise.shape)
    train = rng.normal(size=(2, 2))
    records, _ = power.experiment(256, 0.5, 1, train, noise, u)
    with patch.object(power, "SEEDS", range(1, 3)):
        summary = list(power.intervals(records + [dict(r, seed=2) for r in records]))
    assert len(records) == 130
    assert len(summary) == 113
    assert {r["measure"] for r in summary} == {
        "narrow_minus_wide",
        "recent_minus_equal",
        "risk_over_prediction",
        "log_over_variance",
    }
