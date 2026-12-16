from itertools import product

from scripts import orbit_diagnostics as stats


def test_switch_sign_and_grouping():
    data = {}
    panels = list(stats.contrasts())
    arms = {m for a, b, *_ in panels for m in (a, b)}
    fields = {k for *_, u, v in panels for k in (u, v)}
    for f, d, m, s in product(("plus", "minus", "moving", "two"), stats.DESIGNS, arms, stats.SEEDS):
        r = dict.fromkeys(fields, 0.01) | dict(id_ok="True", attempt="1")
        if m == "physical_4":
            r.update(adaptive_short=0.03, swap=0.02, short=0.012)
            if f == "plus" and s == 44001 and d == "quarter":
                r["id_ok"] = "False"
        if m == "learned_4":
            r.update(swap=0.04)
        data["orbits_" + f + "_" + d, m, s] = r
    tests, pairs = stats.compute(data)
    assert len(pairs) == 648 * 24
    assert [r["direction"] for r in tests[:6]] == [1, 1, -1, 1, 0, 0]
    assert tests[1]["candidate"] == 0.01 and tests[1]["baseline"] == 0.02
    assert tests[54]["qualified"] == tests[55]["qualified"] == tests[56]["qualified"] == 23
    assert tests[54]["direction"] == 0 and tests[57]["direction"] == 1
    assert tests[0]["p_holm"] == 2**-23 * 648


def test_bridge_family():
    models = list(range(22))
    row = dict(
        id_ok="True",
        attempt="1",
        direct=0.01,
        before=0.005,
        nearest=0.006,
        after=0.01,
        corrected=0.012,
        subtract=0.005,
    )
    data = {
        (f"orbits_{f}_{d}", m, s): row
        for f, d, m, s in product(
            ("plus", "minus", "moving", "two"), stats.DESIGNS, models, stats.SEEDS
        )
    }
    tests, pairs = stats.compute(data, models)
    assert len(pairs) == 726 * 24
    assert tests[0]["p_holm"] == 726 * 2**-23 and tests[0]["direction"] == 1
    assert tests[1]["direction"] == -1
    assert sum(r["ties"] == 24 for r in tests) == 66
