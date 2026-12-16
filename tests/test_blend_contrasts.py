import pytest
from blends import READOUTS, installed, summary
from harness import TASKS
from scripts.blend_contrasts import SEEDS, contrast, decision, hypotheses, verify


def test_readout_controls_and_additivity_error():
    with installed():
        bank = TASKS["blend_valve"].batches(17, 40)
    target = {k: y.numpy() for k, (_, y) in bank.items()}
    raw = {k: 0.9 * v for k, v in target.items()}
    scores = summary(raw, target)
    r = dict(passed=1)
    for g, v in scores.items():
        r.update({g + "_" + k: x for k, x in v.items()})
    verify(r, "ridge_liquid")
    for k in READOUTS:
        assert r[k + "_change"] == pytest.approx(0, abs=2e-6)
    with pytest.raises(ValueError, match="linearity"):
        verify(r | {"mean_max_defect": 0.2}, "ridge_liquid")


def test_exact_family_two_sided_effect_and_information_floor():
    g = list(hypotheses([str(i) for i in range(27)]))
    assert 4 * len(g) == 4 * len(set(g)) == 22896
    values = {
        ("lag", m, s): dict(passed=1, longer_rmse=e, longer_floor=0.08)
        for m, e in (("a", 0.03), ("b", 0.18))
        for s in SEEDS
    }
    for a, b, e, d in (
        ("a", "floor", 0.05, 1),
        ("a", "b", 0.15, 1),
        ("b", "a", -0.15, -1),
    ):
        row = contrast("lag", a, b, "longer_rmse", values)
        assert row["n"] == 32 and row["benefit"] == pytest.approx(e)
        assert decision(row | {"p_holm": 0.01}) == d
        assert decision(row | {"p_holm": 0.01, "qualified": 31}) == 0
        assert decision(row | {"p_holm": 0.01, "benefit": 0.0001}) == 0
        assert decision(row | {"p_holm": 0.1}) == 0
    values["lag", "b", SEEDS[-1]]["passed"] = 0
    assert contrast("lag", "a", "b", "longer_rmse", values)["p"] == 1
