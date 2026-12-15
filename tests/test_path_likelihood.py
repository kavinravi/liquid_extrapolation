import numpy as np
import pytest

from scripts import path_likelihood as paths
from scripts.signed_modes import coordinates, quadratic, spectrum


def test_one_change_enumeration_and_derivative():
    n, m, q, k = 40, 5, 4, 2
    plan = paths.design(n, k, q, m)
    x = np.random.default_rng(3031).normal(size=(n, 10))
    y, z = coordinates(x, m, plan)
    transfers = paths.weights(y, k, plan)
    terms = paths.coefficients(*transfers)
    direct, expansion = paths.unrestricted(z, plan["R"], transfers, terms)
    partial = plan["observed"] @ y.transpose(0, 2, 1)
    complete = x.reshape(m, n // m, -1)
    expected = transfers[0].copy()
    for i, start in enumerate((-1, 1)):
        diag = plan["observed"] @ plan["transfer"] @ np.array([start, start])
        np.testing.assert_allclose(
            expected[..., i, i],
            (1 + np.exp(-k / m)) / 2 * np.exp(diag @ complete - 0.5 * diag @ diag),
            atol=5e-15,
        )

        def enumerate_paths(data, observed):
            p = 0.0
            for j in range(n // m):
                v = start * np.sqrt(q / n) * np.where(np.arange(n // m) < j, 1, -1)
                if observed:
                    v = plan["observed"] @ (plan["observed"].T @ v)
                p += np.exp(v @ data - 0.5 * v @ v)
            return p * (1 - np.exp(-k / m)) / 2 / (n // m)

        np.testing.assert_allclose(
            expected[..., i, 1 - i], enumerate_paths(partial, True), atol=3e-15
        )
        expected[..., i, 1 - i] = enumerate_paths(complete, False)

    def posterior(t):
        prob = np.array([0.5, 0.5])
        for M in transfers[0] + t * (expected - transfers[0]):
            prob = (prob[..., None, :] @ M).squeeze(1)
        return (prob @ np.array([-1, 1])) / prob.sum(1)

    np.testing.assert_allclose(direct, posterior(1), atol=4e-15)
    np.testing.assert_allclose(terms[0], posterior(0), atol=2e-15)
    np.testing.assert_allclose(
        expansion - terms[0], (posterior(1e-5) - posterior(-1e-5)) / 2e-5, atol=4e-11
    )


@pytest.mark.parametrize("count", (0, 6, 14))
def test_last_scalar_against_dense_orthogonal_projection(count):
    n, m, q, k = 48, 6, 3, 2
    plan = paths.design(n, k, q, m)
    x = np.random.default_rng(142).normal(size=(n, 15))
    y, z = coordinates(x, m, plan)
    _, _, base, mu, linear = quadratic(y, k, q, plan)
    terms = paths.coefficients(*paths.weights(y, k, plan))
    raw = paths.adaptive(z, plan, terms, mu, linear, base, count)
    r = plan["R"]
    shifts = np.kron(np.eye(m), r)
    intercept, cp, cm = terms
    for j, sample in enumerate(z):
        for method in ("signed", "magnitude"):
            if method == "magnitude":
                directions = np.eye(len(sample))[raw["ids"][j]]
            else:
                directions = np.zeros((count, len(sample)))
                for i, (p, b) in enumerate(zip(raw["pos"][j], raw["neg"][j], strict=True)):
                    if p >= 0:
                        directions[i, p] = np.sqrt(mu[j, p])
                    if b >= 0:
                        directions[i, b] = -np.sqrt(-mu[j, b])
                    directions[i] /= np.linalg.norm(directions[i]) or 1
                np.testing.assert_allclose(directions @ sample, raw["mix"][j], atol=1e-14)
            proj = directions.T @ directions
            observed = proj @ sample
            if method == "signed":
                selected, diagonal = paths.projection(
                    z.shape, spectrum(mu, count), raw["mix"], r.shape[1]
                )
                np.testing.assert_allclose(observed, selected[j], atol=1e-14)
                np.testing.assert_allclose(np.diag(proj), diagonal[j], atol=1e-14)
            a, b = cp[:, j].ravel(), cm[:, j].ravel()
            offset = 0.5 * np.sum((shifts @ proj) ** 2, 1)
            u = np.exp(shifts @ observed - offset)
            v = np.exp(-shifts @ observed - offset)
            expected = intercept[j] + a @ (u - 1) + b @ (v - 1)
            direction = (a * u - b * v) @ shifts @ (np.eye(len(sample)) - proj)
            np.testing.assert_allclose(raw[method + "_pre"][j], expected, atol=1e-14)
            np.testing.assert_allclose(raw[method + "_last"][j], direction @ sample, atol=1e-14)
            if count == 0:
                value, w = paths.last_direction(r, terms)
                np.testing.assert_allclose(value + paths.read(w, z), raw[method], atol=1e-14)
    assert np.allclose(raw["signed"], raw["signed_pre"] + raw["signed_last"])


def test_budget_and_interval_inventory():
    from scripts.one_change import CASES, DESIGNS, FINE, GRIDS, SEEDS, compare, intervals, score
    from scripts.bridge_constant import design
    from scripts.bridges import exact

    k, q, n = 1, 1, 128
    x = np.random.default_rng(13).normal(size=(n, 8))
    f, _ = exact(x, k, q)
    fixed = {}
    for m in (4, 16):
        fixed[m], active, data = score(
            x,
            f,
            np.ones(len(f)),
            k,
            q,
            m,
            paths.design(n, k, q, m),
            (32,) if m == 4 else (),
            design(n, k, q, m),
        )
        if m == 4:
            small = active[0]
            assert data["d32_mix"].shape == (8, 23)
            np.testing.assert_allclose(small["signed"], np.mean((data["d32_signed"] - f) ** 2))
    item = compare({32: (4,)}, k, q, 0, fixed, [(4, small)])[0]
    assert item["extra"] == fixed[16]["one"]
    rows = [
        item | dict(seed=s, k=k, q=q, d=d, m=m)
        for s in SEEDS
        for k, q in CASES
        for d, ms in DESIGNS.items()
        for m in ms
    ]
    checks = [
        fixed[4] | dict(seed=s, k=k, q=q, grid=g, m=m)
        for s in SEEDS
        for k, q in CASES
        for g, ms in (("long", GRIDS), ("fine", FINE))
        for m in ms
    ]
    assert len(rows) == 576 and len(checks) == 768
    assert len(list(intervals(rows, checks))) == 436
