import numpy as np
import pytest

from scripts import endpoint_tournament as t


def records():
    rng = np.random.default_rng(231)
    m = t.SIZES[-1]
    return rng.random(m), 1 + rng.random(m), rng.standard_normal(m)


def test_linear_integrals_and_scores_against_pointwise_formula():
    x, r, noise = records()
    g = np.arange(32) / 32
    d = np.stack([0.035 + 0.05 * np.sin(2 * np.pi * g), 0.068 + 0.024 * np.cos(4 * np.pi * g)])
    b, h = 0.20, 1 / 8
    y = 0.25 * r + 0.05 * noise
    out = t.compare(d, x, r, y, b, h)
    scores = out["values"]
    np.testing.assert_array_equal(scores, -scores.swapaxes(-2, -1))
    delta = d[0] - d[1]

    def f(z):
        return np.interp(z, g, delta, period=1)

    bracket = -2 * t.p.window(r - h) * f(x)
    for a in d:
        inv, rho = t.pullback(x, np.r_[a + g, 1 + a[0]])
        bracket += t.p.window(r) * rho * f(inv)
    # Two Gaussian nodes per segment are exact on these quadratic integrands.
    nodes = (g[:, None] + (1 + np.array([-1, 1]) / np.sqrt(3)) / 64).ravel()
    exact = np.mean(f(nodes) ** 2)
    assert out["distances"][0, 1] == pytest.approx(exact, abs=1e-15)
    for c, idx in [(b, 0), (0, 3)]:
        const = np.mean(f(nodes) * np.interp(nodes, g, d.sum(axis=0) - 2 * c * h, period=1))
        series = const + bracket * (y - c * r)
        for j, m in enumerate(t.SIZES):
            assert scores[j, idx, 0, 1] == pytest.approx(series[:m].mean(), abs=1e-15)
            if c:
                for i, k in enumerate((3, 9), 1):
                    blocks = np.arange(m) * k // m
                    truth = np.median([series[:m][blocks == a].mean() for a in range(k)])
                    assert scores[j, i, 0, 1] == pytest.approx(truth, abs=1e-15)


def test_tie_and_direction_on_exact_translation():
    x, r, _ = records()
    d = np.tile(np.array([0.12, 0.10, 0.05, 0.10])[:, None], (1, 16))
    res = t.compare(d, x, r, 0.2 * r, 0.2, 0.5)
    np.testing.assert_array_equal(res["choice"][:, :3], 1)
    assert (res["values"][:, :3, 0, 1] > 0).all()
    d[0, 1] -= 0.5
    with pytest.raises(ValueError, match="Noninvertible"):
        t.compare(d, x, r, r, 1, 0.5)


def test_cycle_resolved_by_largest_distance_of_defeat():
    vals = np.array([[0, 1, -1], [-1, 0, 1], [1, -1, 0]])
    dist = (np.subtract.outer([0, 4, 5], [0, 4, 5])) ** 2
    chosen, largest = t.decide(dist, vals)
    assert chosen == 1
    np.testing.assert_array_equal(largest, [16, 1, 25])
