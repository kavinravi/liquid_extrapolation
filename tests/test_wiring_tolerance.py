"""Independent angular checks for signed variation of the measurement weights."""

import numpy as np
import pytest
from scripts import wiring_tolerance as w


def direct(d, angles):
    c = np.cos(angles)
    s = np.sin(angles)
    return d[:, 0] * c * c + 2 * d[:, 1] * c * s + d[:, 2] * s * s


def test_angular_sweep_brackets_dense_full_grid():
    rng = np.random.default_rng(9289)
    for v in [0, 0.123, 0.7, 1.55]:
        for g in (1.0, 1.35, 2.0):
            d = rng.normal(size=(11, 3))
            got, x = w.minimum(w.polar(d), v * 2, g)
            centers = np.arange(20001)[:, None] * np.pi / 20001
            # Each term is minimized at an endpoint or an accessible eigenvector.
            e, z = np.linalg.eigh(d[:, [0, 1, 1, 2]].reshape(-1, 2, 2))
            inside = abs(
                z[:, 0, 0] * np.cos(centers) + z[:, 1, 0] * np.sin(centers)
            ) >= np.cos(v)
            q = np.where(
                inside,
                e[:, 0],
                np.minimum(direct(d, centers + v), direct(d, centers - v)),
            )
            grid = np.min(np.minimum(q, q * g * g).mean(1))
            assert -1e-10 <= grid - got < 1e-5
            assert got == pytest.approx(w.value(w.polar(d), x, v * 2, g))


def test_boundaries_equal_axes_and_constant_errors():
    d = np.array([[1, 0, -1], [-1, 0, 1], [2, 0, 2], [0, 0, 0], [-1, 0, -1]], float)
    for r in (0, 0.3, 0.7, np.pi / 2, 2.5, np.pi):
        got, _ = w.minimum(w.polar(d), r, 1)
        assert got == pytest.approx((1 - 2 * np.sin(min(r, np.pi / 2))) / 5)
    assert w.bracket(d, 1, False)["low"] == pytest.approx(15.0, abs=0.001)
    assert w.bracket(d, 2, False)["status"] == "fails_at_zero"
    assert w.bracket(d[2:3], 2, False)["status"] == "full_circle"
    assert w.bracket(d[3:4], 1, True)["status"] == "fails_at_zero"
    with pytest.raises(ValueError):
        w.minimum(w.polar(d), 4, 1)


def test_fixed_difference_and_adversarial_orientation():
    # Width of the cone preserving a positive margin around (1,-1).
    d = np.array([[0.0, -1.0, 0.0]])
    for gain in (1, 2):
        r = w.bracket(d, gain, True)
        assert r["low"] <= 45 <= r["high"] and r["status"] == "limited"
        assert w.bracket(d, gain, False)["status"] == "fails_at_zero"


@pytest.mark.skipif(not w.FILE.exists(), reason="Needs the compact panel")
def test_reported_filter_tolerance_via_independent_eigenvectors():
    # Directly minimize on short arcs. Bound the unsampled center angles by
    # the average spectral gap, a Lipschitz bound per radian of direction.
    with np.load(w.FILE, allow_pickle=False) as f:
        difference = f["filters"] - f[w.MODEL]
    certified = []
    for i in (0, 1, 2):
        assert w.NAMES[i] != "blend_direct"
        for j, d in enumerate(difference[i]):
            eig, z = np.linalg.eigh(d[:, [0, 1, 1, 2]].reshape(-1, 2, 2))

            def check(center, h):
                v = np.deg2rad(h)
                cost = np.minimum(direct(d, center + v), direct(d, center - v))
                overlap = abs(z[:, 0, 0] * np.cos(center) + z[:, 1, 0] * np.sin(center))
                return np.mean(np.where(overlap >= np.cos(v), eig[:, 0], cost), axis=-1)

            assert check(-np.pi / 4, 16) > 0
            for n in (128, 512, 2048, 8192):
                y = check(np.arange(n)[:, None] * np.pi / n, 7)
                bound = y.min() - np.mean(eig[:, 1] - eig[:, 0]) * np.pi / (2 * n)
                if bound > 0:
                    break
            certified.append(bound)
            if w.NAMES[i] == "blend_lag" and w.SEEDS[j] == 84228:
                assert check(np.deg2rad(2.5623), 7.31) < 0
                assert check(-np.pi / 4, 16.63) < 0
    assert len(certified) == 96 and min(certified) > 0
