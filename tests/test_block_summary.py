from decimal import Decimal, localcontext

import numpy as np
import pytest

from galerkin.knots import evaluate, evolve, knots, steps, summary
from scripts.galerkin_scores import exact


def commands(centers, t):
    z = np.array(centers)
    result = []
    for i in range(len(centers)):
        result.append([z[i], t])
        z = evolve(z, steps(result[-1:]))[0]
    return np.array(result)


def test_knots_include_exact_jumps_and_repetitions():
    centers = [-0.2, 0.32, 0.1, 0.32, -0.3]
    raw = commands(centers, 0.0625)
    c = steps(raw)
    x, mass = knots(c)
    np.testing.assert_allclose(x, centers, atol=1e-13, rtol=0)
    for v in set(centers):
        h = 1e-5
        rp = np.exp(evolve(v + h * np.array([-1.0, 0, 1]), c)[1] - evolve(0.0, c)[1])
        np.testing.assert_allclose(
            (rp[0] + rp[2] - 2 * rp[1]) / h, mass[np.array(centers) == v].sum(), atol=1e-8
        )
    pts = np.linspace(-1, 1, 201)
    out = evolve(pts, c)[0]
    np.testing.assert_allclose(out, exact(pts, raw, "abs")[-1, :, 0], atol=1e-14, rtol=0)
    saved = summary(c, (x, mass), 2000)
    np.testing.assert_allclose(evaluate(pts, saved), out, atol=1e-13)


def test_exterior_knots_and_collapsed_cells():
    c = steps([(1.0, 1.0), (-0.6, 0.25), (-0.6, 0.25)])
    roots = knots(c)
    np.testing.assert_allclose(roots[0], [1, -1, -1], atol=1e-13)
    pts = np.linspace(-1, 1, 243)
    for m in (1, 4, 128):
        grid, f, r = summary(c, roots, m)
        assert np.all(np.diff(grid) >= 0) and (r > 0).all()
        if m == 128:
            assert np.any(np.diff(grid) == 0)
        np.testing.assert_allclose(evaluate(pts, (grid, f, r)), evolve(pts, c)[0], atol=1e-13)


@pytest.mark.parametrize("n", [2, 4, 8, 16])
def test_matched_multisets_and_cross_ratio(n):
    t = 1 / (32 * 26 * n)
    h = 1 / 256 / n
    base = commands(-0.25 + (np.arange(n) + 0.5) * 0.5 / n, t)
    v = np.random.default_rng(n).uniform(-1, 1, n)
    j = n // 2
    v[j] = 1
    a = base.copy()
    b = base.copy()
    a[:, 0] += 4 * h * v
    b[:, 0] -= 4 * h * v
    left = steps(np.vstack([a, [1, np.log(8) / 2], b]))
    right = steps(np.vstack([b, [1, np.log(8) / 2], a]))
    assert sorted(map(tuple, left)) == sorted(map(tuple, right))
    x, mass = knots(left)
    other, _ = knots(right)
    xi = x[j]
    assert not ((other > xi - 2 * h) & (other < xi + h)).any()
    dev = []
    # The common long hold nearly merges all four outputs. Form the differences before rounding.
    with localcontext() as ctx:
        ctx.prec = 55
        for coeff in (left, right):
            pts = [Decimal(float(xi)) + i * Decimal(h) for i in (-2, -1, 0, 1)]
            for u, dt, _, _ in coeff:
                center = Decimal(float(u))
                decay = (-2 * Decimal(float(dt))).exp()
                pts = [
                    center + decay * (z - center) / (1 + 3 * (1 - decay) * abs(z - center))
                    for z in pts
                ]
            d, e, f = np.diff(pts)
            dev.append(float((1 + e / d) * (1 + e / f) - 4))
    r = np.exp(evolve(xi, left)[1] - evolve(0.0, left)[1])
    assert abs(dev[1]) < 1e-35
    np.testing.assert_allclose(dev[0], 2 * h * mass[j] / r, rtol=1e-10, atol=1e-18)


def test_cubic_sensitivity_kernel():
    for m in [2, 4, 8]:
        n = 2 * m
        t = np.linspace(0, 0.5, n + 1)
        a = np.exp(-2 * t)
        b = 3 * (1 - a * a)
        R = 0.36
        r = b / (1 + b * R)
        sigma = (1 + b * R) ** 1.5 / a
        s = r / r[-1]
        x = np.sqrt(R * (1 - s))
        v = np.random.default_rng(m).normal(size=m)
        coeff = np.diff(sigma * r).reshape(-1, 2) @ np.array([1, -1])
        v -= coeff * (coeff @ v) / (coeff @ coeff)
        w = np.stack((v, -v), 1).ravel()
        d = -sigma * np.diff(np.r_[0, w, 0])
        assert abs(d @ r) < 1e-12
        kernel = (1 - R * r[-1] * np.outer(s, s)) ** 1.5
        assert d @ kernel @ d > 0
        analytic = a[-1] / (1 + b[-1] * x * x) ** 1.5 * (kernel @ d)

        def solve(h):
            return exact(x, np.stack((w * h, np.diff(t)), 1), "cubic")[-1, :, 0]

        np.testing.assert_allclose(
            analytic, (solve(1e-5) - solve(-1e-5)) / 2e-5, rtol=1e-7, atol=1e-9
        )
