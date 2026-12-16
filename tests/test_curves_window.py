import numpy as np
import pytest

from scripts import curves_window as w


def test_pooling_agrees_with_fit_and_ignores_oracle():
    rng = np.random.default_rng(62896)
    v = w.d.unit(rng.normal(size=(4, 256, 5)))
    actual = w.directions("pool", v, 2)
    xs = np.arange(-8, 9)
    model = np.column_stack((np.ones(len(xs)), xs))
    for j in (0, 21, 254):
        trend = np.linalg.lstsq(model, v[2, (xs + j) % 256], rcond=None)[0][1]
        trend -= trend @ v[2, j] * v[2, j]
        np.testing.assert_allclose(actual[2, j], trend / np.linalg.norm(trend), atol=1e-14)
    np.testing.assert_array_equal(w.directions("pool", v, 5), w.d.tangent(v))
    with pytest.raises(ValueError):
        w.directions("ideal", v, 2)


@pytest.mark.parametrize("steps,mode", [(3, "pool"), (6, "fixed"), (6, "pool")])
def test_preserve_queries_and_change_roles_independently(steps, mode):
    s = w.a.c.system(62897, "loops")
    k, i = np.indices((4, 128))
    v = w.d.unit(
        s.field(k, i * (2 * np.pi / 128)) + np.random.default_rng(17).normal(0, 0.02, (4, 128, 5))
    )
    base, gain = w.d.probes(s.axes, v, steps, "stretch")
    for left, right in (("near", mode), (mode, "near")):
        changed, h = w.probes(w.d.probes, s.axes, v, steps, "stretch", left, right)
        assert h == gain
        np.testing.assert_array_equal(base[:, 0], changed[:, 0])
        np.testing.assert_array_equal(base[:, :, :6], changed[:, :, :6])
        np.testing.assert_array_equal(base[:, :, 11:], changed[:, :, 11:])
        for j in (1, 2):
            same = (right, left)[j - 1] == "near" or (steps == 6 and mode == "pool")
            assert np.array_equal(changed[:, j::2], base[:, j::2]) == same
        np.testing.assert_allclose(np.linalg.norm(changed[:, :, 6:11], axis=-1), 3, atol=3e-15)


def test_match_original_estimator_and_counts():
    seed = 62898
    s = w.a.c.system(seed, "ripple")
    noise = w.a.c.mixing.noise(seed, 131072)
    orig = w.d.probes
    for budget, n, cap in w.SIZES:
        a, v, t, raw = w.a.fit(s, seed, budget, n, cap, "stretch", noise)
        axes, states, tokens, log = w.fit(s, seed, budget, n, cap, "near", "near", noise)
        assert w.d.probes is orig
        np.testing.assert_array_equal(axes, a)
        np.testing.assert_array_equal(states, v)
        assert t == tokens and log.keys() == raw.keys()
        for key in log:
            np.testing.assert_array_equal(log[key], raw[key])
        _, new, other, _ = w.fit(s, seed, budget, n, cap, "pool", "pool", noise)
        assert other == t
        np.testing.assert_array_equal(new[:2], v[:2])
