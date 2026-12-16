import numpy as np

from scripts.voltage_controls import compare, fit
from voltages.response import FEATURES


def test_jump_and_updated_filters_do_not_depend_on_subdivisions():
    k = np.arange(8)
    base = np.r_[0, np.repeat(np.arange(30) % 2, 4)]
    u = np.stack([base * (-1) ** j for j in k])
    y = 3.5 + 0.08 * u
    groups = {
        "train": (k[:4], k[:4], y[:4]),
        "ordinary": (k[:4], k[:4], y[:4]),
        "novel": (k[4:], k[4:], y[4:]),
    }
    weights = fit(u, groups["train"])
    assert len(weights) == 10 and (FEATURES, 1e-7) in weights
    for first, second in (("ordinary", "coarse"), ("divided", "novel")):
        rows, arrays = compare(first, u, groups, weights)
        other, store = compare(second, u, groups, weights)
        assert min(r["rmse"] for r in rows) < 0.05
        for i, (r, z) in enumerate(zip(rows, other, strict=True)):
            assert abs(r["rmse"] - z["rmse"]) < 1e-8
            key = f"prediction_{i}"
            np.testing.assert_allclose(arrays[key][:, 1::2], store[key], atol=1e-10)
