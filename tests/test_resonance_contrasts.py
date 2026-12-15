import pytest

from scripts.resonance_contrasts import FIELDS, TESTS, contrasts


def test_guardrails_and_family():
    tasks = ["a", "b"]
    seeds = list(range(12))
    rows = {}
    for t in tasks:
        for seed in seeds:
            for model in {a for pair in TESTS for a in pair}:
                v = {"free16": 0.1, "sq16": 0.2}.get(model, 0.4)
                rows[t, seed, model] = dict.fromkeys(FIELDS, v) | dict(
                    qualified=True, restarted=False, zero=0.5, long_zero=0.5
                )
    r, p = contrasts(rows, tasks, seeds)
    assert len(r) == 16 and len(p) == 192
    assert all(test["passes"] and test["p_holm"] == 16 / 2048 for test in r)
    key = ("a", 9, "free16")
    base = rows.pop(key)
    assert contrasts(rows, tasks, seeds)[0][0]["p"] == 1
    for change in (
        dict(qualified=False),
        dict(restarted=True),
        dict(early=4),
        dict(late=4),
        dict(reverse=4),
        dict(long=4),
    ):
        rows[key] = base | change
        assert not contrasts(rows, tasks, seeds)[0][0]["passes"]
    rows[key] = base | dict(zero=0.55)
    with pytest.raises(ValueError, match="reference"):
        contrasts(rows, tasks, seeds)
