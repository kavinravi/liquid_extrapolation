import numpy as np
import pytest

from scripts import mixing_grid as grid
from scripts.mixing_design import AMP, fit, mixing


def test_menu_start_and_slopes():
    for seed in range(20):
        estimate = mixing.phases(seed + 854)
        for name, bits in (("track2", 2), ("snap3", 3), ("track6", 6), ("reset", 2), ("prefix", 2)):
            x = grid.command(estimate, 16, name)
            assert np.count_nonzero(x[..., 2:6]) == 64
            if name != "reset":
                assert not x[:, :, 0:2].any()
            u, v = x[..., 6:8].transpose(2, 0, 1)
            radius = np.hypot(u, v)
            assert (radius <= AMP + 1e-14).all()
            np.testing.assert_allclose(radius[:, 2 if name == "prefix" else 0 :], AMP)
            a = np.arctan2(-v, u)
            np.testing.assert_allclose(a, grid.snap(a, bits), atol=1e-14)
            np.testing.assert_allclose(x[:, -1, 10], grid.snap(x[:, -1, 10], 2))
            z = x[:, 0, :2]
            for j, (zz, jac) in enumerate(fit.path(x, estimate)):
                k = x[:, j, 2:6].argmax(1)
                held = k // 2
                if name.startswith("track"):
                    expected = z[np.arange(4), held] + estimate[k]
                    assert np.cos(expected - a[:, j]).min() >= np.cos(np.pi / 2**bits) - 1e-12
                if name == "prefix" and j == 1:
                    target = (grid.snap(estimate, 2) - estimate).reshape(2, 2).T
                    np.testing.assert_allclose(zz, np.tile(target, (2, 1)), atol=1e-14)
                z = zz.copy()
            pred, g, s = fit.response((zz, jac), x[:, -1, 8:11])
            assert s.min() > 1 - 1e-10
            np.testing.assert_allclose(pred, mixing.observe(x, estimate), atol=1e-10)
            if name.startswith("track"):
                d = AMP * np.cos(np.pi / 2**bits)
                f, h = 0, 1
                for _ in range(16):
                    f, h = h, f + d * h
                assert (
                    min(np.linalg.svd(s[:, None] * g, compute_uv=False))
                    >= (h - 1) * (1 - 1 / d) - 2
                )
    with pytest.raises(ValueError):
        grid.command(estimate, 4, "track1")


def test_grid_label_pairing_and_design_information():
    seed = 45
    true = mixing.phases(seed)
    y = mixing.noise(seed, 4096)
    for name in ("track2", "snap2", "reset", "prefix"):
        est, cov, log = grid.learn(true, y, 10, name, seed)
        assert np.all(np.isfinite(est)) and np.linalg.eigvalsh(cov)[0] > 0
        end = log["coarse"].size
        for j in range(1, 11):
            v = log[f"estimate_{j - 1}"] if j > 1 else log["initial"]
            x = grid.command(v, j, name)
            np.testing.assert_array_equal(x, log[f"commands_{j}"])
            labels = log[f"labels_{j}"]
            np.testing.assert_allclose(
                labels.reshape(-1, 4) - mixing.observe(x, true),
                y[end : end + len(labels)].reshape(-1, 4),
                atol=1e-14,
            )
            end += len(labels)
        assert end == len(y)


def test_direct_high_precision_response():
    from scripts import mixing_errors as e, mixing_extremes as x

    k, uv = e.probes(39, 6, 31)
    offset = np.array([0.04, 0.03, -0.01, 0.02])
    cov = np.eye(4) * 1e-5
    expected = dict(e.relative(k, uv, offset, cov, [31], np.longdouble))[31]
    for i, y in enumerate(expected["soft"]):
        mp = x.reference(k[:, i], uv[:, i], offset, cov, 80)
        assert abs(y - mp) < 1e-12


def test_periodic_phase_subtraction_preserves_small_offsets():
    import mpmath as mp
    from scripts.mixing_offsets import difference

    v = np.array([3.14, -3.13, 0.0000123456789, 1.0])
    w = np.array([-3.14, 3.14, 0.000012345678900001, -0.000002])
    with mp.workdps(60):
        ref = [
            mp.arg(mp.exp(mp.j * (mp.mpf(float(x)) - mp.mpf(float(y)))))
            for x, y in zip(v, w, strict=True)
        ]
        expected = np.array([str(u) for u in ref], dtype=np.longdouble)
    delta = difference(v, w)
    assert delta[2] == expected[2]
    np.testing.assert_allclose(delta, expected, rtol=0, atol=5e-19)
