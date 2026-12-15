import mpmath as mp
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from scripts.return_timing import signal, shift
from scripts.timing_horizon import flow, prepare, lengths, measure


@pytest.mark.parametrize("d", [1, 2, 3])
def test_angular_tangent_and_short_position(d):
    with mp.workdps(135):
        for j in (2, 8, 16):
            for mid in (True, False):
                s = signal(d, j, mid)
                a = flow(d, j, 2, 0, 0, 0, mid)[0]
                b, db, *_ = flow(d, j, 2, 0, 0, 0.7, mid)
                np.testing.assert_allclose(float((b - a).real), shift(s, 0.7), atol=0, rtol=2e-14)
                val = s[0] * s[2] * np.sin(s[1] - 0.7 * s[2])
                np.testing.assert_allclose(float(db.real), val, rtol=2e-14, atol=0)
        n = lengths(d, 12)[0]
        theta, trace = prepare(d, 12, n)
        assert abs(mp.mpf(trace[-1]["residual"])) < mp.mpf("1e-20")
        with mp.workdps(165):
            for mid in (False, True):
                rows = measure(d, 12, n, mid, theta, True)
                assert len(rows) == 5
                if not mid:
                    assert abs(float(rows[0]["value"])) < 1e-20


@pytest.mark.parametrize("mid", [True, False])
def test_flow_ivp(mid):
    theta, psi = 0.33, 0.52
    v = np.exp(1j * psi)
    z = np.exp(1j * theta)
    w = 0j
    for i in range(8):
        x, y = (v, z) if i % 2 else (z, v)
        t = np.arccos(0.125) if not i else (np.pi / 4 if i == 7 and mid else np.pi / 2)
        for k, dt in [(-1, np.pi / 2), (y * (1 + 0.75 * (abs(y) ** 2 - 1)), t)]:
            sol = solve_ivp(
                lambda _, p: [k * p[1], -np.conj(k) * p[0]],
                (0, dt),
                [x, w],
                method="DOP853",
                rtol=1e-12,
                atol=1e-14,
            )
            assert sol.success
            x, w = sol.y[:, -1]
        z, v = (y, x) if i % 2 else (x, y)
    with mp.workdps(60):
        f, _, u, norm = flow(1, 3, 8, theta, psi, 0.75, mid)
        assert abs(norm) < 1e-55
        assert abs(complex(f) - z * v) < 2.0e-10
        assert abs(complex(u) - w) < 2.0e-10
