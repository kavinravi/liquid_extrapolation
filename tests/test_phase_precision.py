import numpy as np
import pytest
from scipy.special import roots_legendre

from scripts.phase_precision import A, B, RATE, SIGMA, N, average, design, experiment, horizon, laws
from phase import OMEGA, SLOPE, simulate


@pytest.mark.parametrize("time", [0.03, 1, 5, 128])
def test_direct_quadrature_and_close_frequencies(time):
    u, w = roots_legendre(512)
    t = time * (u + 1) / 2
    p = np.array([0.256, 0.381, 0.586, 0.74])
    phase = np.arccos(np.sqrt(p[:, None]))
    x = OMEGA + SLOPE * p
    y = np.array([1.1, 1.78, 1.55, 2.13])
    for zz in (y, x + 1e-10, x):
        z1 = np.sin((x + zz)[:, None] * t / 2 - phase)
        z2 = np.sin((x - zz)[:, None] * t / 2)
        expected = 2 * p * ((z1 * z2) ** 2 @ w)
        np.testing.assert_allclose(average(p, x, zz, time), expected, rtol=4e-12, atol=1e-34)


def test_no_observation_and_release_phase():
    rng = np.random.default_rng(854)
    p = rng.uniform(A, B, 180)
    t = rng.uniform(1, 1000, len(p))
    controls = np.zeros((len(t), 2, 2))
    controls[:, 0, 0] = 0.5
    controls[:, 0, 1] = np.arccos(1 - 2 * p) / RATE
    controls[:, 1, 1] = t
    wave = np.sqrt(p) * np.cos((OMEGA + SLOPE * p) * t - np.arccos(np.sqrt(p)))
    np.testing.assert_allclose(simulate(controls, "spin")[:, -1], wave, atol=1e-12, rtol=0)


def test_radius_design_and_regularities():
    for n in N:
        for sigma in SIGMA:
            for hole in (True, False):
                p, idx = design(n, sigma, hole)
                assert p[0] == A and p[-1] == B and min(np.diff(p)) > 0
                assert len(idx) == n and np.bincount(idx).min() >= 1
                if hole:
                    assert np.all((p <= 0.375) | (p >= 0.625))
    x = np.linspace(A, B, 60001)
    for k, f in laws(232, 64, 16).items():
        y = f(x)
        assert y[0] == RATE and np.all((y >= 1) & (y <= 2.2))
        assert abs(np.diff(y)).max() <= 3 * (x[1] - x[0])
        assert abs(np.diff(y, n=2)).max() <= 100 * (x[1] - x[0]) ** 2
        if k == "between":
            grid = np.linspace(A, B, 16)
            np.testing.assert_array_equal(f(grid), OMEGA + SLOPE * grid)


def test_exact_line_and_hole_pairs():
    e = np.linspace(0.251, 0.749, 60)
    raw = {}
    rows = list(experiment(12, 32, 0.0, e, raw))
    replay = {}
    assert rows == list(experiment(12, 32, 0.0, e, replay))
    assert len(rows) == 21
    for key, v in raw.items():
        np.testing.assert_array_equal(replay[key], v)
    for row in rows:
        if row["law"] == "line":
            assert row["frequency_rmse"] < 3e-15 and row["censored"]
        if row["law"] == "pair":
            assert 1 < row["horizon"] < 100
            u, w = roots_legendre(128)
            fp, fm = (raw[f"n32_s0_{tag}_rates"][0] for tag in ("plus", "minus"))

            def wave(rate):
                return np.sqrt(e[:, None]) * np.cos(
                    rate[:, None] * 16 * (u + 1) - np.arccos(np.sqrt(e[:, None]))
                )

            expected = ((wave(fp) - wave(fm)) ** 2 @ w).mean() / 8
            assert row["mse_32"] == pytest.approx(expected, abs=1e-13)
            assert 0.01 < row["mse_1024"] < np.mean(e * ((e > 0.375) & (e < 0.625)))
    np.testing.assert_array_equal(raw["n32_s0_plus_dataset"], raw["n32_s0_minus_dataset"])
    assert raw["n32_s0_plus_mse"].shape == (4, 31, len(e))


def test_crossing():
    e = np.array([0.35, 0.509])
    x = np.array([1.21, 1.66])
    _, times = horizon(e, x, np.stack((x, x + 0.01, x + 0.0001)))
    assert np.isinf(times[0]) and 1 < times[1] < times[2]
    for g, t in zip((x + 0.01, x + 0.0001), times[1:], strict=True):
        assert average(e, x, g, t).mean() == pytest.approx(0.01, abs=2e-9)


def test_medians_and_reassignment():
    from scripts.phase_gap import evaluate, oracle
    from scripts.precision_summary import N, summarize

    seed = 15501
    e = np.linspace(0.251, 0.748, 61)
    data = {"energy": e}
    list(experiment(seed, 64, 0.03, e, data))
    changed = {}
    pair = list(evaluate(seed, 64, data, changed))
    assert len(pair) == 2 and pair[0]["law"] == "plus"
    assert pair[0]["horizon"] != pair[1]["horizon"]
    errors = [r["error"] for r in oracle()]
    assert errors[0] == 0.5 and np.all(np.diff(errors) < 0)
    draws = np.random.default_rng(933).integers(3, size=(28, 3))
    runs = N[None, :] ** 0.4 * np.arange(1, 4)[:, None]
    bands, fit = summarize(runs, draws)
    np.testing.assert_array_equal(bands[0], runs[1])
    np.testing.assert_allclose(list(fit.values()), 0.4)
