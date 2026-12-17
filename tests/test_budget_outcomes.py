import pytest
from scripts.budget_outcomes import decide


def test_both_controls_and_training_modes():
    rows = [
        dict(control=c, metric=k, matched="1", direction="1")
        for c in ("fresh", "repeat")
        for k in ("a", "b")
    ]
    assert decide(rows)["matched_advantage"]
    rows[0]["matched"] = "0"
    assert decide(rows)["advantage"] and not decide(rows)["matched_advantage"]
    rows[1]["direction"] = "0"
    assert not decide(rows)["advantage"]
    for r in rows:
        r.update(direction="-1", matched="1")
    assert decide(rows)["matched_reverse"]
    with pytest.raises(ValueError, match="Unpaired"):
        decide(rows[1:] + rows[1:2])
