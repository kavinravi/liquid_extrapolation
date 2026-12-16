from fractions import Fraction

import numpy as np

import readouts as r
from scripts.readout_replication import SEEDS


def test_observable_classes_and_frequency_separation():
    checks = []
    for seed in (50991, *SEEDS):
        for name in r.LAWS:
            drift, shear, sensor = r.system(seed, name)
            for a, d in enumerate(drift):
                ratio = Fraction(float(d[1 - a])) / Fraction(float(d[a]))
                # Use Fraction throughout, including the final half-integer subtraction.
                gap = abs(ratio - Fraction(round(2 * ratio), 2))
                checks.append((gap, seed, name, a))
                assert gap > 0 and d[a] > 0
                if name.startswith("blind"):
                    assert not sensor[1:].any() and sensor[0].any()
                    assert not shear[0].any() and shear[1, 0].any()
                else:
                    assert sensor[0].any() and sensor[1].any()
    assert len(checks) == 500 and min(checks)[:2] == (
        Fraction(11559623858196, 2794348233910205),
        51116,
    )


def test_straight_coordinates_under_one_command():
    rng = np.random.default_rng(191)
    z = rng.random((64, 2))
    times = rng.uniform(0, 2, len(z))
    for name in r.LAWS:
        drift, shear, _ = r.system(11, name)
        for a, v in enumerate(drift):

            def coordinates(points):
                k = np.array([1, 2])
                arg = r.TAU * points[:, a, None] * k
                q = (np.sin(arg) * shear[a, :, 0] - np.cos(arg) * shear[a, :, 1]) / (
                    r.TAU * k * v[a]
                )
                result = points.copy()
                result[:, 1 - a] -= q.sum(1)
                return result

            final = r.step(z, np.full(len(z), a), times, drift, shear)
            np.testing.assert_allclose(
                coordinates(final), coordinates(z) + times[:, None] * v, atol=4e-15, rtol=0
            )
