import pytest

from scripts.volume_contrasts import comparisons, compute


def test_conditional_contrasts():
    arms = list(comparisons())
    assert len(arms) == len(set(arms)) == 24
    data = {
        (t, m, s, k): dict(
            conditional="0.1" if m == "clock_point_liquid" else "0.2", id_ok="True", attempt="1"
        )
        for t, a, b in arms
        for m in (a, b)
        for s in range(12)
        for k in ("four", "twice")
    }
    tests, pairs = compute(data, list(range(12)))
    assert len(pairs) == 288 and sum(r["passes"] for r in tests) == 6
    data["volume_abs", "clock_point_liquid", 2, "four"]["attempt"] = "2"
    data["volume_cubic", "clock_point_gru", 4, "twice"]["id_ok"] = "False"
    data["volume_linear", "clock_point_liquid", 4, "twice"]["conditional"] = "2"
    tests, _ = compute(data, list(range(12)))
    assert sum(r["passes"] for r in tests) == 1
    assert tests[8]["qualified"] == 11 and tests[8]["p"] == 1
    with pytest.raises(ValueError):
        compute(data, [0] * 12)
