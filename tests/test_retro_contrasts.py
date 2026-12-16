import pytest
from scipy.stats import t

from scripts import retro_contrasts as r


def test_families_and_draws(monkeypatch):
    methods, seeds = r.design()
    assert set(seeds).isdisjoint(r.config("retro_pilot")["seeds"])
    assert len(set(r.hypotheses(methods))) * len(r.TASKS) == 12452
    assert len(set(r.SIMILAR)) * len(r.TASKS) == 32
    cfg = {n: r.config(n) for n in ("retro_pilot", "retro_a", "retro_b")}
    cfg["retro_b"]["models"]["raw_gru"]["kwargs"]["parent"] = "blend_a"
    monkeypatch.setattr(r, "config", cfg.__getitem__)
    with pytest.raises(ValueError, match="design"):
        r.design()


def test_equivalence_uses_paired_interval_and_full_qualification():
    seeds = range(24)
    a, b = "raw_liquid", "raw_gru"
    d = {}
    for s in seeds:
        d["lag", a, s] = dict(longer_rmse=0.02 * s, passed=1)
        d["lag", b, s] = dict(longer_rmse=0.02 * s + 0.003 * (-1) ** s, passed=1)

    def comparison():
        return r.contrast("lag", a, b, "longer_rmse", d, seeds, True)

    result = comparison()
    assert result["equivalent"] == 1
    assert result["high"] == pytest.approx(t.ppf(1 - 0.05 / 64, 23) * 0.003 / 23**0.5)
    d["lag", a, 0]["passed"] = 0
    assert comparison()["equivalent"] == 0
    d["lag", a, 0].update(passed=1, longer_rmse=0.12)
    assert abs(comparison()["benefit"]) < 0.01
    assert comparison()["equivalent"] == 0


def test_decisions_include_all_ties_and_absolute_worse_mean():
    d = {
        ("valve", "raw", s): dict(eight_rmse=0.13, eight_floor=0.1, passed=1)
        for s in range(24)
    }
    result = r.contrast("valve", "raw", "floor", "eight_rmse", d, range(24))
    r.holm([result])
    assert r.decision(result) == -1
    assert not r.decision(dict(result, ties=12))
    assert not r.decision(dict(result, target=-0.4))
    assert not r.decision(dict(result, qualified=23))
    assert not r.decision(dict(result, high=0))
    assert not r.decision(dict(result, p_holm=0.0501))
    plus = dict(result, benefit=0.03, wins=24, low=0.01, high=0.04)
    assert r.decision(plus) == 1
    assert not r.decision(dict(plus, benefit=0.0019, reference=0.005))
