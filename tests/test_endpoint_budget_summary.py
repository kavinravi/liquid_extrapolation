import pytest

from scripts import endpoint_budget_summary as s


def test_equal_budget_guard_and_refit_keeps_half_sample_comparator():
    group = {
        k: dict(
            half="0.5",
            full=str(i + 1),
            late=str(i + 1),
            guard=str(k == "drift"),
            direct=str(k == "narrow"),
            roll=str(i == 0),
            prior=str(k == "ode"),
            margin="-2.5",
            se="1",
        )
        for i, k in enumerate(s.b.p.METHODS)
    }
    floor, choices = s.check(group, "ode")
    assert (
        floor == 1 and choices["guard"] == (9, "drift") and choices["guard_half"] == (0.5, "drift")
    )
    assert choices["direct"] == (2, "narrow") and choices["prior"] == (8, "ode")
    group["narrow"]["margin"] = "-2.501"
    with pytest.raises(ValueError, match="selection"):
        s.check(group, "ode")
    stats = s.describe([(0.5, 1, "wide"), (11, 1, "drift")])
    assert stats["larger_ten"] == 0.5 and stats["mse"] == 5.75 and stats["maximum"] == 11


def test_disjoint_populations_and_no_cross_draw_votes():
    seeds = s.SEEDS
    loss = {}
    for seed in seeds:
        for k in s.CASES:
            for a, c in s.PAIRS:
                loss[seed, k, a] = 1
                loss[seed, k, c] = 4 if k[0] in s.PANELS["original"] else 0.25
    tests, draws = s.comparisons(loss, seeds)
    assert len(draws) == 1440 and len(tests) == 30
    results = {r["panel"]: r for r in tests if r["control"] == "prior"}
    assert results["all"]["ties"] == 48 and results["all"]["direction"] == 0
    assert results["original"]["direction"] == 1 and results["new"]["direction"] == -1
    del loss[seeds[0], s.CASES[0], "prior"]
    with pytest.raises(KeyError):
        s.comparisons(loss, seeds)
