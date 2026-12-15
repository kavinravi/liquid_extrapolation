import mpmath as mp
import numpy as np
import pytest

from exchange import simulate
from scripts.exchange_identification import design, geometry, sensor, shift, recover


@pytest.mark.parametrize("k", [2, 3, 4, 5, 7, 12, 32, 48, 256])
def test_controls_and_identical_states(k):
    j = 5
    n, m, a, matrix = design(j, k)
    if k >= 4:
        da, db, dc = "00", "11", "10"
        pad = da * (k // 2 - n - m)
        words = [pad + da * m + dc * n, pad + db * m + dc * n, pad + dc * n + db * m]
    else:
        words = ["1", "10", "11"]
    trajectories = []
    for mid in (False, True):
        params = sensor(a, matrix, mid)
        yref = shift(params, (1 - 0.7 * matrix.T / matrix.sum(1)) / 2) + params[0] * np.cos(
            params[1]
        )
        for i, word in enumerate(words):
            x = np.zeros((1, len(word) + 1, 6))
            x[..., 4:] = 1.0
            x[0, -1, 3] = 1.0
            x[0, -1, 4] = 0.5 if mid else 1.0
            x[0, :-1, 5] = [2 * np.arccos(2.0**-j) / np.pi if b == "1" else 1.0 for b in word]
            if k >= 4:
                x[0, 0, :2] = [-np.pi / 4, np.pi / 2]
            for q, clock in enumerate(("state", "power", "local")):
                y, p, h = simulate(x, (np.zeros(2), 0.7, 0), clock=clock)
                np.testing.assert_allclose(np.sum(abs(h) ** 2, -1), 2, atol=1.0e-12, rtol=0)
                assert abs(p[0, -1] - (1 - matrix[i, q])) < 1.0e-12
                assert abs(y[0, -1] - yref[q, i]) < 1.0e-12
                trajectories.append(h[0, -2])
    if k >= 4:
        np.testing.assert_allclose(
            np.array(trajectories) - trajectories[0], 0, atol=1.0e-12, rtol=0
        )


def test_noiseless_fit():
    truth = np.random.default_rng(31165).uniform(-1.0, 1.0, size=(64, 3))
    for j in (5, 8, 12):
        for p in (1, 2, j // 2, j, 2 * j):
            for mid in (True, False):
                row, _, params, matrix, se = geometry(j, p, mid)
                data = shift(params, (1 - truth @ matrix.T / matrix.sum(1)) / 2)
                np.testing.assert_allclose(
                    recover(params, matrix, data), truth, atol=1.0e-9, rtol=0
                )
                assert row["gap"] > 0 and min(se) > 0


@pytest.mark.parametrize("j,p", [(5, 1), (5, 6), (12, 12), (12, 24), (24, 50)])
def test_independent_power_and_signal(j, p):
    with mp.workdps(110):
        r, tags, params, matrix, se = geometry(j, p, False)
        e = mp.mpf(2) ** -j
        v = mp.sqrt(1 - e**2)
        D = mp.matrix([[-v, -mp.j * e], [-mp.j * e, -v]])
        Q = mp.matrix([[v**2, e**2], [e**2, v**2]])
        n, m = r["n"], r["m"]
        if p >= 2:
            u = D**n
            c, w = abs(u[0, 0]), abs(u[1, 0])
        for i in range(3):
            if p == 1:
                base = mp.matrix([[v, -e], [e, v]]) ** [1, 1, 2][i]
                c, w = base[0, 0], base[1, 0]
                power = [1, 1, 2][i]
                last = [1, 0, 1][i]
            else:
                power = n if i == 0 else n + 2 * m
                last = int(i == 2)
            for ix, (name, val) in enumerate(
                zip(
                    ("state", "power", "local"),
                    (w * w, (Q**power)[0, 1], e * e * last),
                    strict=True,
                )
            ):
                np.testing.assert_allclose(matrix[i, ix], float(val), rtol=1.0e-13, atol=0)

                def response(g):
                    return c * (mp.sin(mp.pi * c * g / 2) - w * mp.cos(mp.pi * c * g / 2))

                diff = response(1 - mp.mpf(".7") * val) - response(1)
                np.testing.assert_allclose(r[f"{name}_signal_{i}"], float(diff), atol=0, rtol=1e-13)
