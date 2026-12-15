import pytest

from scripts import conditional_contrasts as c


def sample():
    row = {"id_ok": "True", "attempt": "1"}
    for k in ("joint", "mild", "third", "third_mild"):
        row.update({k: ".8", "zero_" + k: ".7", "bank_" + k: k})
    return row


def test_signs_eligibility_and_multiplicity(monkeypatch):
    assert len(set(c.comparisons())) == 162
    assert sum(t != u for t, _, u, _, _ in c.comparisons()) == 12
    keys = {(t, m) for t, m, _, _, _ in c.comparisons()} | {
        (u, n) for _, _, u, n, _ in c.comparisons()
    }
    seeds = range(16)
    data = {(t, m, s): sample() for t, m in keys for s in seeds}
    for s in seeds:
        data["conditional_open", "basis", s].update(
            joint=".3", mild=".6", third=".4", third_mild=".1"
        )
    data["conditional_open", "basis_four", 0]["attempt"] = "2"
    data["conditional_open", "pooled", 1]["id_ok"] = "False"
    monkeypatch.setattr(c, "effect", lambda v: dict(p=0.0001, low=min(v), benefit=sum(v) / len(v)))
    tests, pairs = c.compute(data, seeds)
    assert len(pairs) == 16 * 162
    accepted = [t for t in tests if t["passes"]]
    assert len(accepted) == 7 and all(t["p_holm"] == pytest.approx(0.0162) for t in accepted)
    assert all(t["candidate_beats_zero"] == 1 and t["baseline_beats_zero"] == 0 for t in accepted)
    bad = [t for t in tests if t["qualified"] != 16]
    assert len(bad) == 2 and all(t["p"] == 1 and not t["passes"] for t in bad)


def test_guards():
    a, b = sample(), sample()
    a.update(joint=".4", mild=".81")
    r = c.pair(a, b, "joint")
    assert r["benefit"] == 0.4 and r["mild"] < 0
    assert not c.passes(r | dict(qualified=16, p_holm=0.003, low=0.3))
    b["bank_mild"] = "unpaired"
    with pytest.raises(ValueError, match="Different evaluation cases"):
        c.pair(a, b, "joint")
