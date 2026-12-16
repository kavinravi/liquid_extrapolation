import pytest
from scripts import schedule_contrasts as c


def test_decision_family_and_direction():
    roster = list(c.comparisons())
    assert len(roster) == len(set(roster)) == 3960
    assert set(c.CONTROLS).issubset(c.PAIRS)
    assert sum(bool(k[1]) for k in roster) == 360
    row = dict(
        n=32,
        qualified=32,
        wins=31,
        ties=0,
        p_holm=0.035,
        benefit=0.01,
        low=0.003,
        high=0.017,
        other="",
        normalized=0,
        metric="regret_longer",
        reference=0.047,
        target=0.037,
    )
    assert c.direction(row) == 1
    for field in [
        dict(p_holm=0.051),
        dict(low=0),
        dict(qualified=31),
        dict(benefit=0.00499),
        dict(reference=0.12),
        dict(wins=16),
    ]:
        assert c.direction(row | field) == 0
    assert c.direction(row | dict(benefit=-0.01, high=-0.003, low=-0.017, wins=1)) == -1


def test_matched_interaction_changes_units_once():
    tasks = ("schedule_lag_hidden", "schedule_lag_visible", "schedule_lag_direct")
    data = {}
    for s in range(4):
        for t, (a, b, scale) in zip(
            tasks, [(0.1, 0.4, 2), (0.2, 0.3, 2), (0.3, 0.4, 1)], strict=True
        ):
            for m, v in (("model", a), ("control", b)):
                data[t, m, s] = dict(
                    longer=v,
                    id=v / 4,
                    margin=0.75 * v,
                    scale_longer=scale,
                    scale_id=1,
                    regret_longer=v,
                    passed=int(s != 0 or t != tasks[2]),
                )

    def paired(other, metric):
        return c.compare(data, range(4), tasks[0], other, "model", "control", metric)

    assert paired("", "longer")["benefit"] == pytest.approx(0.3)
    assert paired(tasks[1], "longer")["benefit"] == pytest.approx(0.2)
    result = paired(tasks[2], "longer")
    assert result["benefit"] == pytest.approx(0.05)
    assert result["p"] == 1 and result["qualified"] == 3
    assert paired(tasks[2], "margin")["benefit"] == pytest.approx(0)
    assert paired(tasks[2], "regret_longer")["benefit"] == pytest.approx(0.2)
