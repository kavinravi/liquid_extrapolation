import numpy as np
from mpmath import mp
from scipy.integrate import solve_ivp

from scripts.linked import build, collisions, equations, solve


def test_linked_derivative():
    with mp.workdps(60):
        bits = [1, 0, 1, 1]
        p, q, _, _ = solve(bits)
        _, lo, diag, hi = equations(bits, p, q)
        direction = [3, -2, 4, -2, 1, 5]

        def result(h):
            u = [x + h * y for x, y in zip(p, direction[::2] + [0], strict=True)]
            v = [x + h * y for x, y in zip(q, [0] + direction[1::2], strict=True)]
            return equations(bits, u, v)[0]

        h = mp.mpf("1e-18")
        for i, (x, y) in enumerate(zip(result(h), result(-h), strict=True)):
            value = (
                diag[i] * direction[i]
                + lo[i] * (direction[i - 1] if i else 0)
                + hi[i] * (direction + [0])[i + 1]
            )
            assert abs(value - (x - y) / (2 * h)) < 1e-30


def test_linked_forward():
    with mp.workdps(90):
        words, scores, codes, data = build(3)
        assert all(abs(r["max_gap"]) < 1e-30 for r in words)
        assert len(scores) == 6 and codes[-1]["minimum_error"] == 0
        assert data["codes"].shape == (8, 96)
        state = np.zeros(2)
        for u, h in [(0.5, float(words[5]["start"]))] + [(0, 10), (0.5, 10)] * 2:

            def rhs(t, z):
                x, y = z
                return np.array([-y, x - u]) * np.pi * (1 + 2 * ((x - u) ** 2 + y**2)) / 4

            sol = solve_ivp(rhs, [0, h], state, rtol=3e-13, atol=1e-14, method="DOP853")
            assert sol.success
            state = sol.y[:, -1]
        assert abs(state[0] - float(words[5]["last"])) < 1e-7


def test_collisions():
    assert collisions([0, 1, 2, 0, 1, 1], [0, 1, 1, 1, 0, 1]) == dict(
        unique=3, collisions=2, minimum_error=2 / 6
    )
