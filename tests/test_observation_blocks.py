import numpy as np
import pytest

from scripts.bridges import exact
from scripts.irregular_check import probabilities
from scripts.irregular_filter import exact as measured
from scripts.irregular_filter import sensors
from scripts.observation_blocks import bins, edges, evaluate, schedule, transition


def test_short_gaps_static_sign_and_large_flips():
    n = 32
    x = np.random.default_rng(53).normal(size=(n, 6))
    b = np.full(n, np.sqrt(3 / n))
    for k in [0, 1, 100]:
        rate = np.full(n, k / n)
        f, _ = exact(x, k, 3)
        for method in ("end", "equal", "duration", "recent", "omit"):
            p = schedule(b, rate, 2 * n, method)
            np.testing.assert_allclose(evaluate(x, p)["out"], f, atol=1e-13)
            if not k:
                p = schedule(b, rate, 6, method)
                np.testing.assert_allclose(evaluate(x, p)["out"], f, atol=1e-13)
    np.testing.assert_array_equal(transition(np.array([1000, -1000]), -np.inf), [1000, -1000])
    assert transition(100, edges(np.array(1e6))) == 0
    with pytest.raises(ValueError):
        schedule(b, -rate, 64, "equal")
    with pytest.raises(ValueError):
        schedule(b, rate, 64, "invalid")


def test_weighted_bins():
    rng = np.random.default_rng(9)
    for n in range(1, 81):
        w = rng.lognormal(sigma=3, size=n)
        w[::4] = 0
        for m in (1, 2, 3, 7, 16, 23, n):
            cuts = bins(w, m)
            assert cuts[0] == 0 and cuts[-1] == n and len(cuts) == min(m, n) + 1
            assert all(
                z == a + 1 or w[a:z].sum() <= 2 * w.sum() / m + 1e-12
                for a, z in zip(cuts, cuts[1:])
            )
            p = schedule(w, np.ones(n), 2 * m, "recent")
            assert np.diff(p["cuts"]).min() >= 1 and len(p["cuts"]) <= m + 1


def test_irregular_bridge_by_path_weights():
    rng = np.random.default_rng(70)
    x = rng.normal(size=(29, 4))
    b = rng.normal(size=len(x))
    rate = rng.uniform(0, 0.5, len(x))
    theta = np.array([-1, 1])
    sign_pair = np.outer(theta, theta)
    for method in ("equal", "duration", "recent", "omit"):
        plan = schedule(b, rate, 10, method)
        row = np.full((4, 2), 0.5)
        for i, j in zip(plan["cuts"], plan["cuts"][1:]):
            s = np.cumsum(rate[i:j])
            t = s[-1]
            trans = 1 + sign_pair * np.exp(-t)
            mean = (
                np.exp(-s[:, None, None]) * theta[None, :, None]
                + np.exp((s - t)[:, None, None]) * theta[None, None, :]
            ) / trans
            linear = np.einsum("ij,i,iuv->juv", x[i:j], b[i:j], mean)
            if method != "omit":
                linear -= 0.5 * np.einsum("i,iuv->uv", b[i:j] ** 2, mean**2)
            row = np.einsum("ij,ijk->ik", row, trans * np.exp(linear))
            row /= row.sum(1, keepdims=True)
        np.testing.assert_allclose(row @ theta, evaluate(x, plan)["out"], atol=1e-13)


def test_terminal_derivative_and_common_law():
    n, q, k = 64, 8.0, 3
    x = np.random.default_rng(5).normal(size=(n, 7))
    b, rate = np.full(n, np.sqrt(q / n)), np.full(n, k / n)
    amount = x * b[:, None]
    y, diagnostics = measured(amount, rate, True)
    direct = probabilities(x, b, rate)
    np.testing.assert_allclose(y, direct["posterior"], atol=1e-13)
    ref, _ = exact(x, k, q)
    np.testing.assert_allclose(y, ref, atol=1e-14, rtol=0)
    for j in (1, 2, 3):
        i = n * j // 4
        dy = np.zeros_like(amount)
        dy[i - 1] = 1e-5
        grad = (measured(amount + dy, rate) - measured(amount - dy, rate)) / 2e-5
        np.testing.assert_allclose(grad, diagnostics[f"observed{j}"] ** 2, atol=1e-10)
        np.testing.assert_allclose(grad, direct[f"observed{j}"] ** 2, atol=1e-10)
        density = np.ones(x.shape[1])
        pos = (np.tanh(diagnostics[f"prefix{j}"]) + 1) / 2
        for a in amount[i:]:
            pos = 0.5 + (pos - 0.5) * np.exp(-k / n)
            plus = pos * np.exp(a - q / (2 * n))
            minus = (1 - pos) * np.exp(-a - q / (2 * n))
            density *= plus + minus
            pos = plus / (plus + minus)
        identity = np.exp(-0.5 * (n - i) * (k + q) / n) / np.cosh(diagnostics[f"prefix{j}"])
        np.testing.assert_allclose(density * diagnostics[f"observed{j}"], identity, rtol=1e-12)
        np.testing.assert_allclose(density, direct[f"ratio{j}"], rtol=1e-12)
        np.testing.assert_allclose(identity, direct[f"expected{j}"], rtol=1e-12)


def test_schedules_at_full_size():
    for design in ("even", "irregular", "weak_tail"):
        b, rate = sensors(design, 512)
        assert b @ b == pytest.approx(512)
        assert rate.sum() == pytest.approx(3)
        for d in (8, 16, 32, 64, 128, 256):
            plan = schedule(b, rate, d, "recent")
            assert len(plan["cuts"]) == 1 + d // 2
            assert plan["cuts"][0] > 0
            assert np.all(plan["cross"] >= 0)
