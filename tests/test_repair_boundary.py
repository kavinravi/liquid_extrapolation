import mpmath as mp
import numpy as np
import pytest

from interference import simulate
from scripts.interference_depth import alternatives
from scripts.repair_boundary import coefficients, series, initial, labels, trajectory, compute


def inputs(m, theta, d):
    x = np.zeros((1, m + 2, 6))
    x[0, 0, :3] = [2 * theta / np.pi, 0.25, 1]
    x[0, :, 3] = labels(m)
    x[..., 4:] = 1
    x[0, :2, 5] = np.arccos(d) * 2 / np.pi
    return x


def matrix_step(x, prior):
    p = np.eye(3, dtype=complex)
    d = np.eye(3)
    start = np.array([np.exp(1j * np.pi / 2 * u) for u in x[0, 0, :2]] + [0.0])
    result = []
    for j, i in enumerate(x[0, :, 3].astype(int)):
        y = 1 - i
        ref = prior[j, y]
        phi = np.angle(ref)
        z = abs(ref) * np.pi / 2 * x[0, j, 5] * (1 + abs(ref) ** 2) / 2
        a = np.eye(3, dtype=complex)
        a[i, i] = np.sin(z) * np.exp(1j * phi)
        a[2, 2] = a[i, i].conjugate()
        a[i, 2], a[2, i] = -np.cos(z), np.cos(z)
        b = np.eye(3)
        b[i, y] = 1
        b[i, 2] = np.angle((p @ start)[y]) - phi
        p, d = a @ p, b @ d
        result.append((p @ start) * np.exp(1j * np.array([d[0, 2], d[1, 2], 0])))
    return np.vstack([start, *result])


@pytest.mark.parametrize("m", [1, 4, 9, 12])
def test_independent_matrix_pass(m):
    d = 0.078
    x = inputs(m, 0.11, d)
    params = np.array([0.5, 0.0, 0.0])
    ref = simulate(x, (params, 0))[2]
    b = np.broadcast_to(params, (*x.shape[:2], 3))
    ctrl = dict(alternatives(x, b, 3))
    with mp.workdps(78):
        a, h = mp.mpf(".11"), mp.mpf(".078")
        p = initial(a, h, m)
        true, norm = trajectory(a, h, m)
        assert norm < 1e-73
        np.testing.assert_allclose(np.array(true, complex)[1:, :3], ref[0], atol=1e-12, rtol=0)
        ordinary = p
        for k in range(1, 4):
            expected = matrix_step(x, np.array(p, complex))
            p, _ = trajectory(a, h, m, p, True)
            ordinary, _ = trajectory(a, h, m, ordinary, False)
            np.testing.assert_allclose(np.array(p, complex)[:, :3], expected, atol=1e-11, rtol=0)
            out = np.array(ordinary, complex)[1:, :2].prod(axis=1).real
            np.testing.assert_allclose(out, ctrl[f"scan{k}"][0], atol=1e-11, rtol=0)
            for j in range(min(m + 3, k + 2)):
                assert max(abs(p[j][i] - true[j][i]) for i in range(3)) < 1e-66


def test_discounted_period_and_terminal():
    with mp.workdps(80):
        c = coefficients(8)
        assert max(abs(a - b) for a, b in zip(c, series(8, 490), strict=True)) < 1e-68
        result, rows, raw = compute(48, 2, c[1])
        assert result["error"] > 1.9 and result["next"] < 0.003
        assert raw["repair2"].shape == (51, 8)
        assert len(rows) == 9
        # The coefficient predicts a signed difference of pi at this scale.
        assert abs(result["predicted"] - result["phase"]) < 0.3
