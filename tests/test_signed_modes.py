import numpy as np
import pytest

from scripts import signed_modes as modes
from scripts.adaptive import score
from scripts.bridge_constant import decode, design


def test_projected_kernel_and_block_derivative():
    n, k, q, m = 96, 2, 4, 8
    x = np.random.default_rng(323).normal(size=(n, 13))
    plan = modes.basis(n, k, q, m)
    y, z = modes.coordinates(x, m, plan)
    A = modes.likelihood(y, plan["transfer"], k)
    orig, eta, base, mu, linear = modes.quadratic(y, k, q, plan)
    other = decode(x, k, q, m, design(n, k, q, m))
    np.testing.assert_allclose(orig, other["original"], atol=2e-15)
    delta = np.array([[0, 1], [1, 0]])

    def direct(i, t):
        state = np.full((len(z), 2), 0.5)
        for j, B in enumerate(A):
            state = np.einsum("bi,bij->bj", state, B if j != i else B + t * delta)
        return (state[:, 1] - state[:, 0]) / state.sum(1)

    for i in range(m):
        np.testing.assert_allclose((direct(i, 1e-5) - direct(i, -1e-5)) / 2e-5, eta[i], atol=5e-9)
    coef = k * q / (4 * m * m)
    np.testing.assert_allclose(base, orig + coef * (eta * other["reduced"]).sum(0), atol=1e-15)
    exact = orig + coef * (eta * other["full"]).sum(0)
    actual = base + (mu * (z * z - 1) + linear * z).sum(1)
    np.testing.assert_allclose(actual, exact, atol=1e-15)
    V = np.hstack((plan["observed"], plan["residual"]))
    np.testing.assert_allclose(V @ V.T, np.eye(len(V)), atol=2e-15)


def test_signed_pairs_and_conditioning():
    rng = np.random.default_rng(83)
    n, k = 16, 6
    mu = np.stack(
        [
            rng.normal(size=n),
            np.arange(n, dtype=float),
            -np.arange(n, dtype=float),
            np.tile([-2, 1, 0, 1], 4),
            np.zeros(n),
        ]
    )
    z = rng.normal(size=mu.shape)
    linear = rng.normal(size=mu.shape)
    answers, risk, raw = modes.compare(mu, linear, z, np.abs(mu[0]), k, 2)
    for i, row in enumerate(mu):
        M = np.diag(row)
        positive = np.sort(row[row > 0])[::-1]
        negative = np.sort(-row[row < 0])[::-1]
        for j, val in ((k, raw["lower"][i]), (k - 1, risk["signed"][i])):
            np.testing.assert_allclose(
                val, 2 * (np.sum(positive[j:] ** 2) + np.sum(negative[j:] ** 2)), atol=3e-13
            )
        for key, ids in (
            ("fixed", raw["fixed_ids"][0]),
            ("magnitude", raw["mag_ids"][i]),
            ("fixed_linear", raw["fixed_ids"][0, :2]),
            ("omit", None),
        ):
            if ids is None:
                P = np.zeros((n, n))
                for a, b, observed in zip(raw["pos"][i], raw["neg"][i], raw["mix"][i], strict=True):
                    w = np.zeros(n)
                    if a >= 0:
                        w[a] = np.sqrt(row[a])
                    if b >= 0:
                        w[b] = -np.sqrt(-row[b])
                    w /= np.linalg.norm(w) or 1.0
                    np.testing.assert_allclose(observed, w @ z[i], atol=1e-14)
                    P += np.outer(w, w)
            else:
                P = np.diag(np.isin(np.arange(n), ids).astype(float))
            L = P if key in ("fixed", "omit") else np.eye(n)
            expected = z[i] @ P @ M @ P @ z[i] - np.trace(P @ M @ P) + linear[i] @ L @ z[i]
            variance = 2 * (np.sum(M * M) - np.sum((P @ M @ P) ** 2)) + np.sum(
                (linear[i] - L @ linear[i]) ** 2
            )
            np.testing.assert_allclose(answers[key][i], expected, atol=1e-13)
            np.testing.assert_allclose(risk[key][i], variance, atol=1e-13)
        w = (np.eye(n) - P) @ (linear[i] + 2 * M @ P @ z[i])
        np.testing.assert_allclose(answers["signed"][i], answers["omit"][i] + w @ z[i], atol=1e-13)
        np.testing.assert_allclose(raw["last"][i], w @ z[i], atol=1e-13)
    assert np.all(risk["signed"] <= risk["magnitude"] + 1e-13)
    with pytest.raises(ValueError):
        modes.compare(mu, linear, z, np.abs(mu[0]), 3, 2)


def test_conditional_variances_and_recorded_outputs():
    n, m, batch = 64, 4, 2000
    k, q, seed = 2, 3, 3251
    rng = np.random.default_rng(seed)
    plan = modes.basis(n, k, q, m)
    rms = modes.prior(rng, batch, k, m, plan)["rms"]
    noise = rng.normal(size=(n, batch))
    budgets = (16, 32)
    bank, rows = score(
        noise,
        rng.random(noise.shape),
        seed,
        k,
        q,
        m,
        budgets,
        plan,
        rms,
        {d: design(n, k, q, d // 2) for d in budgets},
    )
    for d, row in zip(budgets, rows, strict=True):
        prefix = f"d{d}_"
        np.testing.assert_allclose(
            bank[prefix + "signed"], bank[prefix + "omit"] + bank[prefix + "last"], atol=1e-14
        )
        assert row["signed_variance"] <= row["magnitude_variance"]
        assert bank[prefix + "mix"].shape == (batch, d - 2 * m - 1)
        assert np.all(bank[prefix + "fixed_ids"] < n - 2 * m)
        for key in ("fixed", "fixed_linear", "magnitude", "signed", "omit"):
            variance = bank[prefix + key + "_variance"]
            loss = (bank[prefix + key + "_check"] - bank["noise_full"]) ** 2
            assert loss.mean() == row[key + "_check"]
            assert variance.mean() == row[key + "_variance"]
            # Condition on each record's first batch. The variance varies widely across records.
            assert abs(np.mean(loss / variance) - 1) < 0.25
