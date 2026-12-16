from itertools import product

from scripts.curves_summary import METRICS, MODELS, NEW, PANELS, SEEDS, compare, pairs


def test_failure_outcomes_and_short_gates():
    choices = list(pairs())
    assert len(choices) == len(set(map(frozenset, choices))) == 139
    assert set(k for pair in choices for k in pair) == set(MODELS + NEW)
    base = dict.fromkeys(METRICS, 0.0) | dict(failed=False, eligible=True, mixed=0.8, margin=0.8)
    data = {k: base for k in product(PANELS, MODELS + NEW, SEEDS)}
    panel = "circle_strong"
    for seed in SEEDS:
        data[panel, "series_liquid", seed] = base | dict(failed=True, eligible=False)
        data[panel, "full_cap_base_liquid", seed] = base | dict(mixed=0.2, id=0.1, margin=0.1)
    data[panel, "full_cap_base_gru", SEEDS[0]] = base | dict(eligible=False)
    tests, draws = compare(data)
    assert len(draws) == 139 * 6 * 32
    outcomes = {
        (r["control"], r["metric"]): r
        for r in tests
        if r["panel"] == panel and r["model"] == "full_cap_base_liquid"
    }
    assert outcomes["series_liquid", "failed"]["direction"] == 1
    assert outcomes["series_liquid", "id"]["qualified"] == 0
    assert outcomes["series_liquid", "mixed"]["p"] == 1
    assert outcomes["full_cap_base_gru", "id"]["direction"] == -1
    assert outcomes["full_cap_base_gru", "mixed"]["qualified"] == 31
    assert not outcomes["full_cap_base_gru", "margin"]["beyond_id"]
    assert outcomes["cross7", "margin"]["beyond_id"]
