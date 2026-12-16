from itertools import product

import pytest

from scripts import turn_contrasts as tc


def test_separate_command_order_from_the_order_probe_hash():
    item = dict(
        task="turns_rigid_p1_shown_grid",
        family="rigid",
        world="p1",
        timing="grid",
        **dict.fromkeys(tc.turns.SPLITS, "a" * 64),
    )
    labeled = tc.system_columns(item)
    assert labeled["order"] == "shown"
    assert labeled["data_order"] == item["order"] == "a" * 64
    with pytest.raises(ValueError, match="Invalid system"):
        tc.system_columns(item | {"world": "m0"})


def test_data_and_method_comparisons():
    data = {}
    for f, d, m, s in product(tc.turns.FAMILIES, tc.DESIGNS, tc.MODELS, tc.SEEDS):
        a = 0.4 if m == "liquid" else 0.2
        data[f, d, m, s] = dict(
            short=a + (0.2 if d.startswith("hidden") else 0),
            id=0.01,
            zero_id=0.5,
            zero_short=0.5,
            first=True,
            id_ok=m != "standalone" or s != 47001,
        )
    tests, draws = tc.compute(data)
    assert len(draws) == 771 * 24
    r = next(r for r in tests if r["model"] == "liquid" and r["control"] == "gru")
    assert r["direction"] == -1 and r["both"] and r["p_holm"] == 1227 * 2**-23
    key = ("rigid", "shown_stagger", "axis", 47013)
    data[key].update(diagnostic_worlds=1, id_ok=False)
    revised, pairs = tc.compute(data)
    affected = [row for row in revised if row["diagnostic_draws"]]
    assert len(affected) == 16 and all(row["direction"] == 0 and row["p"] == 1 for row in affected)
    assert sum(row["diagnostic_worlds"] for row in pairs) == len(affected)
    assert all(
        r["direction"] == 0 and r["qualified"] == 23
        for r in tests
        if "standalone" in (r["model"], r["control"])
    )
    assert all(
        r["direction"] == 1 and "excess" not in r
        for r in tests
        if r["model"] == "axis" == r["control"]
        and r["design"].startswith("shown")
        and r["control_design"].startswith("hidden")
    )
    with pytest.raises(ValueError, match="Missing draw"):
        data.popitem()
        tc.compute(data)


def test_relative_and_absolute_decisions():
    r = dict(
        n=24,
        wins=24,
        ties=0,
        benefit=0.002,
        low=0.001,
        high=0.003,
        qualified=24,
        p_holm=0.01,
        candidate=0.001,
        baseline=0.003,
    )
    assert tc.direction(r) == 1
    for change in (
        dict(benefit=0.00099),
        dict(baseline=0.021),
        dict(wins=12),
        dict(qualified=23),
        dict(p_holm=0.0501),
    ):
        assert tc.direction(r | change) == 0
