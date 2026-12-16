from itertools import product

import numpy as np
import pytest
from scipy.linalg import expm

from scripts import switch_acquisition as acq
from scripts import switch_measure as sm
from scripts.switch_active import recover


def test_population_includes_all_ordered_time_choices():
    a, g, w, _ = sm.plant(57634, "rotation")
    b, h, *_ = sm.plant(57634, "decay")
    v = sm.population(a, g, dict(rates=b, sensor=h))
    for n in range(4):
        truth, alt = [], []
        for gen, start, out in ((a, g, truth), (b, h, alt)):
            steps = np.concatenate([expm(dt * gen) for dt in (0.37, 1.49)])
            for order in product(range(6), repeat=n):
                out.append(sm.column(steps, start, order))
        np.testing.assert_allclose(
            v[n],
            np.sqrt(
                np.mean(np.sum(np.stack([truth, np.subtract(truth, alt)]) ** 2, axis=-1), axis=1)
            ),
            atol=1e-13,
        )


@pytest.mark.parametrize("shape", sm.SHAPES)
def test_paired_budget_and_resets(shape):
    a, g, _, root = sm.plant(57643, "plus")
    for n in sm.BUDGETS:
        z = np.random.default_rng(57643).normal(0, 0.1, n)
        data, trace, calls, _ = sm.acquire(expm(a), g, root, 1, shape, z)
        clean = np.repeat(trace["truth"], trace["repetitions"])
        assert len(clean) == (n or len(trace["truth"]))
        np.testing.assert_array_equal(clean + z if n else clean, trace["replies"])
        assert np.ptp(trace["repetitions"]) <= 1
        assert all(c[-1] == 0 and len(c) <= 5 for c in calls)
        np.testing.assert_array_equal(sm.pack(calls), trace["orders"])
        for method in data:
            assert method in sm.METHODS
        if not n and shape in ("complete", "adaptive", "triangular"):
            fit = recover(next(iter(data.values())), 1, shape == "triangular", root, sm.TOL)
            np.testing.assert_allclose(fit["rates"], a, atol=1e-7)


def test_hidden_difference():
    p = {}
    for law in sm.LAWS:
        a, g, w, root = sm.plant(57643, law)
        assert bool(root) == (law in sm.motifs.SYSTEMS)
        v = sm.targets(a, g, w)
        p[law] = (v, np.zeros_like(v))
    r = acq.compare(p)
    assert len(r) == 20
    for item in r:
        assert item["predicted"] == 0 and item["difference"] == item["floor"]
        if item["split"] == "clock" and item["panel"] == "grid_damping":
            assert item["floor"] == pytest.approx(0.07**4 / 2)
