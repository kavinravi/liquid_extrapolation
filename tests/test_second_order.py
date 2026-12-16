import numpy as np
import pytest
from scipy.linalg import expm

from harness import TASKS
from plants import coefficients
from scheduling import installed
from scripts import second_order as s


def test_second_order_propagation():
    for k, d in [(7.0, 0.1), (4.0, 4.0), (4.0 + 1e-12, 4.0), (3.0, 9.0), (40.0, 40.0)]:
        for t in (0, 0.03, 0.5, 0.65):
            got = s.advance(0.3, -0.6, -0.4, t, k, d)
            expected = expm(t * np.array([[0, 1], [-k, -d]])) @ np.array([0.7, -0.6])
            np.testing.assert_allclose(got, expected + [-0.4, 0], atol=1e-12)


@pytest.mark.parametrize("law", ["lag", "exchange", "spring", "valve"])
def test_first_point_fits_are_causal(law):
    with installed():
        task = TASKS["schedule_" + law + "_hidden"]
        bank = task.batches(6446, 6, 1024)
    x, y = (v.numpy() for v in bank["train"])
    p, train, val = s.fit(x, y, 2)
    if law != "valve":
        a, b = coefficients(law, 6446)
        if law == "exchange":
            rate = np.array([0.35, 1.65]) * a
            expect = np.stack([rate * b, rate + 1.5 * b], 1)
        elif law == "lag":
            expect = [[a * b, a + b]]
        else:
            expect = [[a * a, 2 * a * b]]
        np.testing.assert_allclose(p, expect, rtol=1e-5)
        q, t = bank["longer"]
        np.testing.assert_allclose(
            s.predict(q.numpy(), p), t.numpy()[..., 0], atol=3e-6
        )
    x[:, 1:] = np.nan
    y[:, 1:] = np.nan
    y[896:, 0] += 4
    z, err, test = s.fit(x, y, 2)
    np.testing.assert_array_equal(p, z)
    assert train == err and test > val


def test_one_pole_recovery_and_order_selection():
    with installed():
        name = "schedule_lag_direct"
        out = list(
            s.run(
                dict(
                    tasks=[name],
                    seeds=[371],
                    training=dict(batch_size=128, steps=5),
                    eval_size=8,
                    case_seed=None,
                ),
                None,
            )
        )
    assert [r["selected"] for r in out] == [1, 0]
    assert out[0]["coef0"] == pytest.approx(coefficients("lag", 371)[0])
    assert out[0]["regret_longer"] == 0 and out[0]["path_longer"] < 1e-6
    assert out[0]["sha256"] == out[1]["sha256"]
