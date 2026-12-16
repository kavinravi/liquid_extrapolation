import numpy as np
import pytest

from scripts import mixing_design as d


def test_amplification_and_labels():
    theta = d.mixing.phases(34)
    n0, n1 = 0, 1
    for size in range(1, 13):
        n0, n1 = n1, n0 + 3 * n1
        x = d.command(theta[None], size)
        np.testing.assert_allclose(np.linalg.norm(x[:, :, 6:8], axis=-1), 3, rtol=1e-14)
        z, jac = list(d.fit.path(x, theta))[-1]
        pred, g, s = d.fit.response((z, jac), x[:, -1, 8:11])
        np.testing.assert_allclose(pred, 0, atol=2e-9)
        assert np.allclose(s, np.sqrt(2))
        row = np.array([n0, 0.0, n1, 0.0])
        row[2 * ((size - 1) % 2)] -= 1
        np.testing.assert_allclose(g[0], row, rtol=1e-12)
        np.testing.assert_allclose(g[1], np.roll(row, 1), rtol=1e-12)
        np.testing.assert_allclose(g[2], np.roll(row, 2), rtol=1e-12)


def test_budget_and_center_policy():
    seed = 69
    theta = d.mixing.phases(seed)
    noise = d.mixing.noise(seed, 4096)
    for method in d.POLICIES:
        v, cov, a = d.estimate(theta, noise, 10, method, seed)
        assert np.linalg.eigvalsh(cov).min() > 0
        offset = a["coarse"].size
        for j in range(1, 11):
            c = a[f"centers_{j}"]
            y = a[f"labels_{j}"]
            val = a[f"clean_{j}"]
            np.testing.assert_allclose(
                y - np.tile(val, len(y) // len(val)), noise[offset : offset + len(y)], atol=1e-14
            )
            offset += len(y)
            if method == "fixed":
                assert not c.any()
            if method == "once":
                np.testing.assert_array_equal(c[0], a["initial"])
            if method == "adaptive":
                np.testing.assert_array_equal(
                    c[0], a[f"estimate_{j - 1}"] if j > 1 else a["initial"]
                )
        assert offset == len(noise)
    assert np.max(abs(v - theta)) < 1e-6
    with pytest.raises(ValueError, match="Insufficient"):
        d.allocation(32, 32)


def test_error_in_the_frame_of_the_teacher():
    from scripts import mixing_errors as e

    k, uv = e.probes(184, 1024, 18)
    theta = d.mixing.phases(201)
    starts = np.random.default_rng(301).uniform(-np.pi, np.pi, (len(k.T), 2))
    x, z = e.original(k, uv, starts, theta)
    error = np.array([0.02, -0.05, 0.05, -0.02])
    cov = np.diag([0.07, 0.09, 0.1, 0.05]) ** 2
    expected = list(d.fit.path(x, theta))[-1][0]
    np.testing.assert_allclose(z, expected, atol=1e-10)
    pred, jac = list(d.fit.path(x, theta + error))[-1]
    out = dict(e.relative(k, uv, error, cov, [18], np.longdouble))[18]
    np.testing.assert_allclose(out["delta"], pred - z, atol=1e-9)
    np.testing.assert_allclose(out["variance"], ((jac @ cov) * jac).sum(2), rtol=1e-9, atol=1e-9)
    p = jac.reshape(len(z), 2, 2, 2).sum(3) + np.eye(2)
    np.testing.assert_allclose(np.log(np.linalg.norm(p, axis=(1, 2))), out["log_norm"], atol=1e-10)
    amplitudes = {
        "point": 1,
        "gate": out["coverage"][:, None],
        "soft": np.exp(-out["variance"] / 2),
    }
    for choice, alpha in amplitudes.items():
        errors = [2 * (np.cos(z + g) - alpha * np.cos(pred + g)) ** 2 for g in (0.0, np.pi / 2)]
        np.testing.assert_allclose(out[choice], np.mean(errors, (0, 2)), atol=1e-10)


def test_exact_zero_and_small_phase_error():
    from scripts import mixing_errors as e

    k, uv = e.probes(17, 324, 48)
    out = dict(e.relative(k, uv, np.zeros(4), np.eye(4), [48]))[48]
    assert not np.any(out["point"])
    for tiny in (1e-11, 1e-23):
        out = dict(e.relative(k, uv, np.full(4, tiny), np.eye(4) * 1e-20, [1]))[1]
        np.testing.assert_allclose(out["point"] / tiny**2, 0.5 * uv[0, :, 1] ** 2, rtol=1e-7)


def test_summary_counts_and_disqualification():
    from scripts import mixing_active_summary as a

    se = tuple(range(24))
    estimates = {}
    scores = {}
    for c in a.CONDITIONS:
        for seed in se:
            estimates[c, seed] = dict(error=0.01 if c[-1] == "adaptive" else 0.1)
            for t in (4, *a.HORIZONS):
                scores[c, seed, t, "soft"] = dict(
                    mse=0.02 if c[-1] == "adaptive" else 0.20, mean_gap=0.0
                )
    scores[(32768, 16, "spread"), 0, 128, "soft"]["mean_gap"] = 0.001
    table, draws = a.compute(estimates, scores, se)
    assert len(table) == 784 and len(draws) == 72 * len(se)
    rows = {
        r["metric"]: r
        for r in table
        if r["labels"] == r["control_labels"] == 32768
        and r["cap"] == r["control_cap"] == 16
        and r["policy"] == "adaptive"
        and r["control"] == "spread"
    }
    assert rows["128"]["qualified"] == 23 and rows["128"]["direction"] == 0
    assert rows["96"]["direction"] == 1
    assert rows["log10_phase_error"]["benefit"] == pytest.approx(1)


def test_allocation_and_alignment():
    from scripts import mixing_active as study

    seed = 345
    true = d.mixing.phases(seed)
    noise = d.mixing.noise(seed, 4096)
    for n, (cap, mode) in ((4096, t) for t in study.DESIGNS):
        v, cov, arrays, cost = study.learn(true, noise[:n], cap, mode, seed)
        assert cost <= cap * n and cost >= n
        assert np.linalg.eigvalsh(cov).min() > 0
        assert (
            arrays["coarse"].size
            + sum(v.size for k, v in arrays.items() if k.startswith("labels_"))
            == n
        )
        assert np.isfinite(v).all()
