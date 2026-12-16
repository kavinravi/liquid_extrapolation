"""The group selection and routing check must also work when groups cross a cut."""

from copy import deepcopy
import csv
from itertools import product
import numpy as np
import pytest

from scripts.flux_history import (
    PANEL,
    OUT,
    RULES,
    SEEDS,
    METHODS,
    MATERIALS,
    paired,
    scores,
    verdicts,
)
from scripts.flux_regions import bins, history, masks
from study.run import file_hash


def test_history_and_groups():
    b = np.stack(
        [
            np.linspace(0.01, 0.03, 9),
            np.linspace(-0.1, -0.14, 9),
            np.linspace(0.1, 0.09, 9),
            np.full(9, 0.02),
        ]
    )
    f = history(b, np.array([1.0, 2.0, 1.0, 1.0]))
    np.testing.assert_allclose(f["speed"], [0.01, 0.01, 0.005, 0])
    labels = masks(f)
    np.testing.assert_array_equal(labels["outward"], [True, True, False, False])
    assert all(np.isfinite(v).all() for v in f.values())
    p = OUT / "flux_history.csv"
    assert file_hash(p) == PANEL
    with p.open() as fp:
        saved = list(csv.DictReader(fp))
    assert len(saved) == 381
    for key, counts in zip(
        RULES,
        ([62, 18, 23, 6], [68, 36, 57, 30], [34, 18, 29, 15], [34, 18, 29, 15]),
        strict=True,
    ):
        assert [
            sum(int(r[key]) for r in saved if r["material"] == m) for m in MATERIALS
        ] == counts


def test_group_spanning_both_sets():
    data = [
        dict(slow=int(i < 3), separate=int(i != 4), group=x)
        for i, x in enumerate([1, 1, 2, 1, 4, 3])
    ]
    _, inside, outside, all_ = bins(data, "slow", 1)
    np.testing.assert_allclose(inside, [0.25, 0.25, 0.5, 0, 0, 0])
    np.testing.assert_allclose(outside, [0, 0, 0, 0.5, 0, 0.5])
    np.testing.assert_allclose(all_, [1 / 9, 1 / 9, 1 / 3, 1 / 9, 0, 1 / 3])


def sample():
    inputs, fit, groups = {}, {}, []
    for material in MATERIALS:
        for i in range(6):
            groups.append(
                dict(
                    material=material,
                    group=i,
                    separate=int(i in (0, 1, 3, 4)),
                    **{k: int(i < 3) for k in RULES},
                )
            )
        for band, m in product(("dense", "fast"), METHODS):
            n = f"flux_{band}_{material.lower()}"
            x = (
                [1, 1, 1, 9, 9, 9]
                if m in ("path_lag_both", "path_ridge_positive")
                else [9, 9, 9, 1, 1, 1]
            )
            inputs[n, m] = np.tile(x, (len(SEEDS), 1))
            for s in SEEDS:
                fit[n, m, s] = dict(
                    passed=1, coarse_rmse=np.sqrt(5), separate_rmse=np.sqrt(5)
                )
    return list(scores(inputs, fit, groups))


def test_all_decisions_and_disqualification():
    table = sample()
    decisions = paired(table)
    assert len(decisions) == 872
    for r in verdicts(decisions):
        assert r["localized"] == r["reversal"] == r["choose"] == 1
        assert r["policy_wins"] == len(METHODS)
    bad = deepcopy(table)
    for row in bad:
        if (
            row["material"] == MATERIALS[0]
            and row["model"] == "path_lag_both"
            and row["seed"] == SEEDS[-1]
        ):
            row["passed"] = 0
    for r in verdicts(paired(bad)):
        assert r["localized"] == r["choose"] == int(r["rule"] == "narrow")
    with pytest.raises(ValueError):
        paired(table[:-1])
    with pytest.raises(ValueError):
        paired(table + [table[0]])
