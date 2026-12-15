import pytest
from scripts.fractional_contrasts import contrasts, decode, SPLITS


def test_families_and_reversals():
    seeds = range(12)
    scores = {
        ("fixed", s, m, r, k): (v + (m == "gru") * 2, True, True)
        for s in seeds
        for m in ("liquid", "gru")
        for r, v in (("blend", 8), ("remainder", 8), ("power", 8), ("quadratic", 4), ("cubic", 1))
        for k in SPLITS
    }

    def test(interrupted=()):
        results, pairs = contrasts(scores, ["fixed"], seeds, set(interrupted))
        assert len(results) == 9 and len(pairs) == 108
        return {r["baseline"]: r for r in results if r["family"] != "cell"}

    base = test()
    assert all(r["passes"] for r in base.values())
    assert base["gru/blend"]["p_holm"] == 4 / 2048
    assert not test(["fixed/0/gru"])["gru/blend"]["passes"]
    for k in SPLITS:
        key = ("fixed", 0, "gru", "blend", k)
        orig = scores.pop(key)
        assert test()["gru/blend"]["p"] == 1
        scores[key] = orig
    key = ("fixed", 0, "gru", "blend", "long")
    for item in [(None, True, True), (10, False, True), (10, True, False)]:
        scores[key] = item
        assert not test()["gru/blend"]["passes"]
    scores[("fixed", 0, "gru", "quadratic", "long")] = (55, True, True)
    scores[key] = (10, True, True)
    assert not test()["gru/blend"]["passes"]


def test_one_and_two_step_requirements():
    row = dict(
        task="x",
        model="gru",
        seed="3",
        rule="quadratic",
        split="double",
        rmse="1",
        finite="True",
        qualified="True",
        double_diff="0.0001",
        id_change="0",
    )

    def matches(**kw):
        return next(iter(decode([row | kw]).values()))[2]

    assert not matches()
    assert matches(double_diff="9.99e-5")
    assert matches(rule="power")
    assert matches(rule="halves", id_change="0.3", double_diff="0")
    with pytest.raises(ValueError):
        matches(id_change="1e-8")
    with pytest.raises(ValueError):
        decode([row, row])
