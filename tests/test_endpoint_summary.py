import numpy as np
import pytest

from scripts import endpoint_summary as s


def test_controls_include_all_iterates_and_distinguish_the_prior_solver():
    pairs = list(s.contrasts(["gru", "mean_4", "adaptive_mean_4"]))
    assert len(pairs) == len(set(pairs)) and len(s.STEPS) == 33
    assert ("gn_drift-8", "drift") in pairs
    assert ("gn_weak-4", "gn_drift-8") in pairs
    assert ("weak", "adaptive_mean_4") in pairs
    assert ("line-2", "weak") in pairs


def test_interval_counts_draws_after_pooling_and_preserves_ties():
    deltas = np.array([[[4, 0], [-4, 0]], [[3, -8], [-1, 0]], [[-1, 0], [-3, 0]]])
    first, second = s.interval(deltas)
    assert first[3:] == (1, 1) and first[0] == pytest.approx(-1 / 3)
    assert second[3:] == (0, 2) and second[1] < -4 / 3 < second[2]


def test_combined_id_and_weighted_qualification_stay_distinct():
    a = s.check_errors(dict(one=3, second=4, short=3, long=1, velocity=5))
    assert a["id_rmse"] == pytest.approx(np.sqrt(12.5))
    table = [dict(a, qualified=True, alpha=0), dict(a, qualified=False, alpha=0.5)]
    r = s.summary(table)
    assert r["n"] == 2 and r["qualified"] == r["rejected"] == r["backtracked"] == 1
    assert r["short"] == 3


def test_read_independent_reductions_without_mutating_raw_drift(tmp_path, monkeypatch):
    (tmp_path / "manifest.json").write_text('{"seed":7,"train":{"x":"data"}}')
    monkeypatch.setattr(s, "STEPS", {("drift", 0): "drift", ("weak", 0): "weak"})
    monkeypatch.setattr(s, "CHECKED", {"weak"})
    raw = dict(
        task="x",
        seed="7",
        train="data",
        iteration="0",
        drift_id="1.0",
        bare_id="2.0",
        norm="0",
        clipped="False",
        velocity="1",
        **{k: "1" for k in s.td.TIMES},
    )
    drift = dict(raw, method="drift", qualified="False", id_rmse="1.0")
    trial = dict(raw, method="weak", qualified="True", id_rmse="0.5", one="0.5", second="0.5")
    check = dict(
        trial,
        solver_max="0",
        goal_max="0",
        scaled_max="0",
        **{p + k: trial[k] for k in s.td.TIMES for p in ("original_", "tight_")},
    )
    table = dict(
        scores=[drift, trial],
        precision=[check],
        timing=[dict(method=m) for m in ("weak", "grid", "project")],
    )
    from collections import defaultdict

    monkeypatch.setattr(s, "read", lambda _, k: [defaultdict(str, r) for r in table[k]])
    check["original_long"] = str(np.nextafter(1.0, 2.0))
    result, _ = s.validate(tmp_path, 7, {"x": "data"})
    assert result["x", "weak"]["qualified"]
    check["original_long"] = "1.00001"
    with pytest.raises(ValueError, match="precision target"):
        s.validate(tmp_path, 7, {"x": "data"})
