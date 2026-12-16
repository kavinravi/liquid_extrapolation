"""Cross-check the matched histories using the step response integrated from rest."""

import numpy as np
import pytest

from scripts.deadlines import cases, CHANNELS


def response(view, k, u, dt):
    age = k * np.cumsum(dt[..., ::-1], axis=-1)[..., ::-1]
    a = np.exp(-age)
    state = np.stack((1 - a, 1 - a * (1 + age), 1 - a * (1 + age + 0.5 * age**2)), -1)
    return (np.diff(u, axis=-1, prepend=0) * (state @ CHANNELS[view])).sum(-1)


@pytest.mark.parametrize("view", CHANNELS)
@pytest.mark.parametrize("tail", (0, 1))
def test_histories_agree_at_both_times_then_split(view, tail):
    pair = cases(view, 910324, tail, count=25)
    a = pair["x"]
    y = pair["truth"]
    expected = response(view, pair["rate"], a[..., 1], a[..., 2])
    np.testing.assert_allclose(y, expected, atol=1e-13, rtol=0)
    np.testing.assert_allclose(
        response(view, pair["rate"], a[..., :-1, 1], a[..., :-1, 2]),
        a[..., -1, 0],
        atol=1e-13,
        rtol=0,
    )
    for i in (0, 1):
        np.testing.assert_array_equal(a[:, :, 0, i, -1, :], a[:, :, 1, 1 - i, -1, :])
        np.testing.assert_allclose(
            expected[0, :, 0, i], expected[0, :, 1, i], rtol=0, atol=1e-13
        )
    first, second = np.diff(y, axis=-1)[..., 0]
    assert np.all(first[:, 0] * second[:, 0] < 0)
    assert np.all(first[:, 1] * second[:, 1] > 0)
    if tail:
        assert np.all(np.ptp(a[..., -2, 1], axis=(2, 3)) == 0)
    assert np.all((0.175 <= a[..., :-1, 2]) & (a[..., :-1, 2] <= 0.325))
    assert np.all(np.abs(a[..., 1]) <= 1)
