from fractions import Fraction as F

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from scripts.clock_witness import WORDS, decay, enclosure, evidence, schedules
from volume import LAWS, reference


def test_rational_bounds():
    result = evidence()
    assert result["cubic"]["lower_bounds"] == dict(affine=0.0076659, projection=0.0058416)
    assert result["abs"]["lower_bounds"] == dict(affine=0.0107761, projection=0.0092324)
    for t in [F(1, 8), F(1, 32)]:
        lower, upper = decay(t)
        assert lower < upper and np.isclose(float(lower), np.exp(-2 * float(t)))
    for law in LAWS:
        for path, y in zip(schedules(), result[law]["last"], strict=True):
            z = 0.0
            for u, _, dt in path:

                def rhs(_, x):
                    r = u - x[0]
                    factor = dict(linear=0, abs=abs(r), cubic=r**2)[law]
                    return [2 * r * (1 + 3 * factor), 1 + 0.6 * x[0]]

                sol = solve_ivp(rhs, (0, dt), [z, 0], rtol=1e-12, atol=1e-14, method="DOP853")
                assert sol.success
                z, mass = sol.y[:, -1]
            assert mass / dt == pytest.approx(y, abs=2e-11)
            lo, hi = enclosure(path, law)
            assert float(lo) - 1e-11 < z < float(hi) + 1e-11


def test_diagonal_contrast_and_deformations():
    gen = np.random.default_rng(890)
    a, b = gen.normal(size=(2, 3, 70))
    starts = gen.normal(size=(2, 70))
    outputs = []
    for word in WORDS:
        state = starts
        for u in word:
            state = state * a[u] + b[u]
        outputs.append(state)
    d = outputs[0] - outputs[1]
    np.testing.assert_allclose(d[0], d[1], atol=1e-13)
    x = schedules()[[0, 1, 3, 2]]
    paths = x.copy()
    paths[:, 17:30, 0] = np.array([1, -1, 1, -1])[:, None]
    steps = np.linspace(0, 1, 101)[:, None, None, None]
    ramp = (x + steps * (paths - x)).reshape(-1, 31, 3)
    for law in ("abs", "cubic"):
        y = reference(ramp, law)[:, -1].reshape(101, 4)
        delta = y[:, ::2] - y[:, 1::2]
        assert delta.min() > 0.012 and (np.diff(delta, axis=0) >= 0).all()
        assert delta[-1, 0] == delta[-1, 1]
