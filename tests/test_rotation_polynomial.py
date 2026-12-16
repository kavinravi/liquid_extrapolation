import numpy as np
import pytest
from numpy.polynomial.legendre import legvander

from scripts import rotation_polynomial as p


@pytest.mark.parametrize("degree", range(4))
def test_recover_bin_polynomial_and_exact_held_moments(degree):
    a = np.random.default_rng(1).normal(size=(5, degree + 1, 3))
    avg = p.averages(degree + 1, degree)
    h = 0.013
    np.testing.assert_allclose(
        p.from_bins(h / (degree + 1) * (avg @ a), h), a, rtol=1e-14, atol=1e-14
    )
    u = np.random.default_rng(2).normal(size=(5, 7, 3))
    nodes = (np.arange(7)[:, None] + 0.5 + np.array([-1, 1]) * np.sqrt(3) / 6) / 7
    v = legvander(2 * nodes - 1, degree).mean(1)
    expected = (2 * np.arange(degree + 1) + 1)[:, None] * (v.T @ u) / 7
    np.testing.assert_allclose(p.projection(u, degree), expected, atol=3e-15)


def test_smooth_projection_rates():
    data = p.restrict(lambda *_: None)
    for family in ("linear", "affine"):
        for size, k in ((3, 4), (6, 4), (9, 2)):
            e = [r["vector"] for r in data if r["query"] == family and r["size"] == size]
            assert abs(np.log2(e[k] / e[k + 1]) - (1 + 2 * size / 3)) < 0.09


def test_product_anchors_and_prefix_detachment():
    rng = np.random.default_rng(3)
    u = rng.normal(size=(4, 16, 3))
    dt = 0.04
    width = 8
    canonical = p.bs.encode(u, dt, width)
    enc = p.encode(u, dt, width, canonical)
    for frame in (np.eye(3), p.bs.exp(rng.normal(size=3))):
        mat = np.column_stack([frame, np.zeros(3)])
        rotations = p.decode(enc, width * dt, mat)
        assert rotations.keys() == p.SIZE.keys()
        for name in ("line_anchor", "quad_anchor"):
            np.testing.assert_allclose(
                rotations[name], frame @ p.bs.exp(canonical["rotation"]) @ frame.T, atol=1e-14
            )
    expected = p.decode(enc, dt * width, mat)
    changed = enc["cubic"].copy()
    changed[..., 2:, :] += 10
    other = p.decode(enc | dict(cubic=changed), dt * width, mat)
    for name in ("line", "line_anchor", "line_bins", "quad_bins", "four"):
        np.testing.assert_array_equal(other[name], expected[name])


def test_polynomial_against_independent_solver():
    v = np.eye(3)
    mat = np.column_stack(
        (np.array([[1.1, 0.1, -0.08], [0.2, 0.9, 0.4], [0.6, -0.1, 0.8]]), [0.1, -0.3, 0.5])
    )
    for width in (1, 2, 3):
        coeff = np.random.default_rng(3).normal(size=(3, width, 3))

        def rate(t):
            return (legvander(2 * t - 1, width - 1) @ coeff)[:, 0]

        target = p.reference(v, rate, mat, 1.0)
        previous = float("inf")
        for r in (1, 2, 4):
            left, right = p.halves(coeff, 1.0, mat, r)
            pred = (right @ left @ v[..., None])[..., 0]
            error = np.linalg.norm(pred - target)
            if width == 1:
                assert error < 1e-12
            else:
                assert error < previous / 20
            previous = error
