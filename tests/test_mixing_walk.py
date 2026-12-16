import numpy as np
import pytest
from scipy.special import jv, roots_legendre

from scripts import mixing_walk as w


def radial(mode, b, A=3.0):
    """Independent integration of squared Fourier coefficients over the projected sphere."""
    x, weights = roots_legendre(120)
    r = (1 + x) / 2
    z = jv(b[..., None], A * r * mode) ** 2
    return z @ (2 * weights * r * (1 - r * r))


def test_translation_and_moment():
    r = 10
    op = w.Square(r)
    for mode in (1, 2, 7, 10):
        p = w.start(r) * 0
        p[mode, 0] = p[0, mode] = 1
        q, gap, clip = op.forward(p)
        b = np.arange(op.half + 1)
        target = radial(mode, b)
        np.testing.assert_allclose(q[mode], target, rtol=2e-13, atol=2e-15)
        np.testing.assert_allclose(2 * (q[mode] @ b**2), 1.5 * mode * mode, rtol=1e-11)
        assert gap + clip < 1e-12
        assert not w.retained(q)[0, 0]
    with pytest.raises(ValueError):
        op.forward(np.eye(r + 1))


def test_signed_modes_and_rank_counts():
    r = 4
    op = w.Square(r)
    ranks = np.array([4, 8, 24, 52, 80])
    p = w.start(r)
    a = np.arange(-r, r + 1)
    b = np.arange(-op.half, op.half)
    true = p[abs(a[:, None]), abs(a)]
    matrix = np.stack([radial(mode, b[None, :] - a[:, None]) for mode in a])
    for _ in range(7):
        q, _, _ = op.forward(p)
        ref = np.einsum("ij,ijk->ik", true, matrix)
        full = np.zeros((len(b), len(b)))
        full[a + op.half] = ref
        full = (full + full.T) / 2
        true = full[abs(b) <= r][:, abs(b) <= r]
        full[np.ix_(abs(b) <= r, abs(b) <= r)] = 0
        p = w.retained(q)
        np.testing.assert_allclose(true[r:, r:], p, atol=1e-14)
        np.testing.assert_allclose(w.mass(p), true.sum(), atol=5e-14)
        for x, y in ((w.top_four(p[1:], ranks), true), (w.first_exit(q, ranks), full)):
            target = np.sort(y.ravel())[::-1].cumsum()[ranks - 1]
            np.testing.assert_allclose(x, target, atol=5e-14)


def test_larger_reference_contains_smaller_bound():
    ranks = np.array([8, 24, 80, 288])
    a = list(w.square_power(8, 24, ranks=ranks))
    b = list(w.square_power(32, 24, ranks=ranks))
    for x, y in zip(a, b, strict=True):
        assert np.all(x["top"] <= y["top"] + 1e-13)
        assert np.all(y["top"] <= x["top"] + x["exit"] + 1e-13)
        assert x["top"][-1] == pytest.approx(x["survival"])
        assert x["survival"] <= y["survival"] + 1e-13
        assert x["alias"] < 1e-20


def test_computation_replays_without_changing_the_first_draw(tmp_path):
    from scripts import mixing_width as width

    class Store:
        def save(self, key, energy):
            path = tmp_path / (key + ".npy")
            if path.exists():
                np.testing.assert_array_equal(np.load(path), energy, strict=True)
            else:
                np.save(path, energy)

    def run():
        return width.compute(Store(), (1, 2, 4), 16, np.array([4, 8, 24, 60, 80]), 8)

    result = run()
    assert len(result["bounds"]) == 45
    assert len(result["numerical"]) == 72
    assert result["bounds"] == run()["bounds"]
    assert len(list(tmp_path.glob("*.npy"))) == 64
    for row in result["bounds"][:5]:
        assert row["lower"] == row["linear_upper"] == 0


def test_tiled_tail_contains_exact_group_selection():
    from scripts import mixing_tail as tail

    ranks = np.array([4, 8, 16, 80, 320])
    blocks = iter(tail.compute(19, 7, 28, ranks))
    for row in w.square_power(19, 28, ranks=ranks):
        for i, rank in enumerate(ranks):
            bound = next(blocks)
            assert bound["t"] == row["t"] and bound["rank"] == rank
            assert bound["survival"] == pytest.approx(row["survival"], abs=5e-14)
            assert bound["top"] == pytest.approx(row["top"][i], abs=5e-14)
            assert bound["allowance"] + 5e-14 >= row["exit"][i]
    assert next(blocks, None) is None
