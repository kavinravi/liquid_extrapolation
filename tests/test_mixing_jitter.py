import numpy as np
import pytest

from scripts import mixing_jitter as j


def test_realized_commands_match_direct_rotation():
    seed = 124
    true = j.d.mixing.phases(seed)
    rng = np.random.default_rng(seed)
    for k, h in ((1, 0), (1, 4), (7, 0), (4, 3)):
        n = 128
        jitter = rng.standard_normal((n, k + h)) * 0.2
        for size in (1, n // 4):
            x = j.d.command(rng.normal(size=(size, 4)), 1 + h)
            y = j.actuate(x, true, k, jitter)
            a = np.repeat(np.tile(x, (n // len(x), 1, 1)), [k] + [1] * h, axis=1)
            u, v = a[:, :, 6:8].copy().transpose(2, 0, 1)
            a[:, :, 6] = u * np.cos(jitter) - v * np.sin(jitter)
            a[:, :, 7] = u * np.sin(jitter) + v * np.cos(jitter)
            np.testing.assert_allclose(y, j.d.mixing.observe(a, true), atol=1e-12)


def test_linearized_variance_and_schedule():
    estimate = j.d.mixing.phases(125)
    for k, h in ((1, 0), (8, 0), (4, 5), (1, 6)):
        x = j.d.command(estimate[None], 1 + h)
        step = 3e-8
        tape = np.repeat(np.eye(k + h), 4, axis=0) * step
        deriv = (j.actuate(x, estimate, k, tape) - j.actuate(x, estimate, k, -tape)) / (2 * step)
        np.testing.assert_allclose((deriv.reshape(-1, 4) ** 2).sum(0), j.variance(k, h), rtol=1e-6)
    for t in range(1, 65):
        for p in j.LEVELS:
            tau = 10.0**-p
            for m in ("repeat", "stop"):
                k, h = j.schedule(t, tau, m)
                assert k + h <= t and (k + h == t if m == "repeat" else k == 1)
                assert j.variance(k, h) * tau**2 <= j.LIMIT**2
                if h < t - 1:
                    assert j.variance(max(1, k - 1), h + 1) * tau**2 > j.LIMIT**2
    with pytest.raises(ValueError):
        j.schedule(1, 1, "stop")


def test_noise_pairing_and_learner_inputs():
    seed = 149
    true = j.d.mixing.phases(seed)
    noise = j.d.mixing.noise(seed, 4096)
    for policy in ("stop2", "repeat2", "discount2", "naive2", "spread2"):
        v, cov, log = j.learn(true, noise, 12, policy, seed)
        assert np.linalg.eigvalsh(cov).min() > 0 and np.isfinite(v).all()
        end = log["coarse"].size
        old, gram = j.calibration(log["coarse"])
        for row in log["stages"]:
            t, size, k, h = map(int, row[:4])
            inflation = row[4]
            y = log[f"labels_{t}"]
            np.testing.assert_allclose(
                y - log[f"sensed_{t}"], noise[end : end + 4 * size], atol=1e-15
            )
            center = log[f"centers_{t}"]
            if policy != "spread2":
                np.testing.assert_array_equal(center[0], old)
            x = j.d.command(center, 1 + h)
            x[:, 0, 6:8] *= k
            old, local, _ = j.d.update(old, gram * inflation, x, y)
            gram = local / inflation
            np.testing.assert_array_equal(old, log[f"estimate_{t}"])
            np.testing.assert_array_equal(gram, log[f"gram_{t}"])
            end += 4 * size
        assert end == len(noise)
        np.testing.assert_array_equal(v, old)


def test_prespecified_design_and_effective_cost():
    from scripts import mixing_jitter_summary as sj, mixing_grid_summary as sg

    for cfg, pairs, n, p in [(j, sj.pairs, 45, 67), (sg.grid, sg.pairs, 52, 102)]:
        assert len(set(cfg.CONDITIONS)) == n
        roster = list(pairs())
        assert len(roster) == len(set(map(frozenset, roster))) == p
        assert set().union(*roster) == set(cfg.CONDITIONS)
    costs = {r["policy"]: r for r in sj.schedules() if r["cap"] == r["t"] == 16}
    assert costs["repeat4"]["active"] == costs["stop4"]["nominal"] == 379328
    assert costs["stop4"]["active"] < costs["repeat4"]["active"]
    assert (costs["repeat4"]["repeated"], costs["repeat4"]["alternating"]) == (12, 4)
