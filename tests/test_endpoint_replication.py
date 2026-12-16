import numpy as np

from scripts import endpoint as e
from scripts.endpoint_convergence import trend
from scripts.endpoint_replication import INITIAL, LENGTHS, SEEDS, clip, id_error, initialize


def test_constant_field_centering_and_initialization():
    drift = np.array([-0.13, 0.04, 0.15, -0.08])
    a = e.arguments(trend(8, 11, drift), None, "basic")
    empty = e.arguments(trend(8, 11, np.zeros_like(drift)), None, "basic")
    b = e.arguments(trend(12, 19, drift), None, "basic")
    for j in (0, 1):
        v, C = initialize(j, drift, empty, a, b)
        assert tuple(v) == INITIAL
        np.testing.assert_allclose(C, np.eye(162), atol=1e-13)
        for beta, _ in v.values():
            truth = np.zeros_like(beta)
            truth[len(truth) // 2] = drift[2 * j : 2 * j + 2]
            np.testing.assert_allclose(beta, truth, atol=1e-13)


def test_inventory_and_combined_id_error():
    assert len(set(SEEDS)) == 24 and not set(SEEDS[0::2]) & set(SEEDS[1::2])
    assert len(INITIAL) + sum(LENGTHS.values()) == 33
    assert np.isclose(id_error(dict(one=3.0, second=4.0)), np.sqrt(12.5))
    u = np.array([3.0, 4.0])
    np.testing.assert_allclose(clip(u), [0.6, 0.8])
    np.testing.assert_array_equal(clip(u * 0.1), u * 0.1)
