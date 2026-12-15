from collections import Counter
import pytest

from scripts.interference_contrasts import comparisons, depth_rules, pair, RULES


def test_comparison_cohort():
    tests = list(comparisons())
    assert len(set(tests)) == len(tests) == 87
    assert Counter(k for k, a, b in tests) == dict(design=20, model=37, continuation=30)
    for k, a, b in tests:
        assert a[0] == "cross"
        if k == "design":
            assert a[1:] == b[1:] and b[0] == "blind"
        elif k == "model":
            assert a[1] != b[1] and a[2] == b[2] == "saved"
        else:
            assert a[:2] == b[:2] and a[2] == "full" and b[2] in RULES
    assert len(depth_rules("large16")) == 34
    assert set(RULES).issubset(depth_rules("small8"))


def test_training_and_continuation_controls():
    seed = 3
    r = dict(
        large8_zero=".5",
        small8_zero=".65",
        true_state=".5",
        true_power="-.3",
        true_local=".4",
        bend="0",
        id_terminal=".1",
        id_baseline=".3",
        id_ok="True",
        attempt="1",
        large8_terminal=".2",
        small8_terminal=".1",
        large8_full=".15",
        small8_full=".06",
        large8_signed=".3",
        small8_signed=".05",
    )
    data = {
        ("cross", "shared", seed): r,
        ("blind", "shared", seed): r | dict(large8_terminal=".35", id_terminal=".15"),
    }
    training = pair(data, seed, ("cross", "shared", "saved"), ("blind", "shared", "saved"))
    assert training["benefit"] == pytest.approx(0.15)
    assert not training["residual"] and training["qualified"]
    frozen = pair(data, seed, ("cross", "shared", "full"), ("cross", "shared", "signed"))
    assert frozen["residual"] and frozen["mild"] == pytest.approx(-0.01)
    assert frozen["benefit"] == pytest.approx(0.15)
    data["blind", "shared", seed]["true_power"] = ".3"
    with pytest.raises((ValueError, RuntimeError)):
        pair(data, seed, ("cross", "shared", "saved"), ("blind", "shared", "saved"))
