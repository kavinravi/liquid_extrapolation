import os
from itertools import product

import numpy as np
import pytest

from scripts.flux_anchor import (
    BANDS,
    MATERIALS,
    aggregate,
    bins,
    fixed,
    scores,
    OUT,
    PRIVATE,
)


def test_group_weighting_per_bin():
    rows = [
        dict(above=i < 4, upper=i < 4, group=k, separate=i != 2)
        for i, k in enumerate((0, 0, 0, 1, 1, 2))
    ]
    (a, x), (b, y), (c, v), (d, w), *_ = bins(rows)
    assert [r["n"] for r in (a, b, c, d)] == [2, 4, 2, 3]
    np.testing.assert_array_equal(w, [0.25, 0.25, 0, 0.5, 0, 0])
    out = scores(np.array([0.0, 1, 1, 4, 8, 6]), np.ones(6), w)
    assert out["wins"] == 0.375 and out["linear"] == 1 and out["positive"] == 1.5
    with pytest.raises(ValueError):
        scores(np.ones(6), np.zeros(6), w)


def test_each_material_and_validation_required():
    rows = []
    for m, k, s, h, b in product(MATERIALS, ("upper", "above"), (0, 1), (0, 1), BANDS):
        rows.append(
            dict(
                material=m,
                rule=k,
                separate=s,
                high=h,
                band=b,
                eligible=1,
                gain=0.2 * h if b == "fast" else 0,
                wins=0.5 + 0.1 * h,
            )
        )
    test = list(aggregate(rows))
    assert (
        len(test) == 24 and sum(t["passed"] for t in test if t["metric"] == "gain") == 8
    )
    for r in rows:
        if r["material"] == MATERIALS[0] and r["band"] == "fast":
            r["eligible"] = 0
    assert not any(r["passed"] for r in aggregate(rows))
    with pytest.raises(ValueError):
        list(aggregate(rows[:-1]))


@pytest.mark.skipif(
    not os.getenv("FLUX_DIR")
    or not (PRIVATE / "flux_dense_3c92_profiles.npz").is_file()
    or not (OUT / "flux_pilot_profiles.json").exists(),
    reason="development archives",
)
def test_previous_development_comparison():
    with np.load(PRIVATE / "flux_dense_3c92_controls.npz", allow_pickle=False) as d:
        v = np.abs(d["coarse_input"][:, 0, 8].astype(float))
    rows = [
        dict(
            material="3C92", above=b > 0.1, upper=b > np.median(v), group=i, separate=1
        )
        for i, b in enumerate(v)
    ]
    data = list(fixed(rows, "flux_pilot", ["3C92"]))
    matched = [
        r
        for r in data
        if r["band"] == "fast" and r["rule"] == "upper" and not r["separate"]
    ]
    assert sum(round(r["wins"] * r["n"]) for r in matched) == 92
    assert matched[1]["gain"] == pytest.approx(0.36329, abs=0.00001)
