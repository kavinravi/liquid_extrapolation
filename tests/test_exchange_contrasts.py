from collections import Counter
import pytest

from scripts.exchange_contrasts import comparisons, pair, passes


def test_pairs_and_gates():
    cases = list(comparisons())
    assert len(set(cases)) == len(cases) == 91
    assert Counter(c[0] for c in cases) == dict(measurement=26, clock=36, layer=29)
    for kind, world, a, b in cases:
        assert a != b
        if kind == "clock":
            assert a[:2] == b[:2] and a[2] == world and b[2] != world
        elif kind == "measurement":
            assert a[1:] == b[1:] and world == "state"
        else:
            assert a[0] == b[0] == "mid"
    good = dict(
        p_holm=0.01,
        low=0.001,
        wins=12,
        qualified=16,
        benefit=0.02,
        baseline=0.19,
        candidate=0.17,
        zero=0.18,
        mild=-0.005,
    )
    assert passes(good)
    for key, value in dict(
        p_holm=0.06,
        low=0,
        wins=11,
        qualified=15,
        benefit=0.018,
        baseline=0.21,
        zero=0.17,
        mild=-0.0051,
    ).items():
        assert not passes(good | {key: value})
    a = dict(
        large4_state=".1", large4_zero_state=".3", small4_state=".02", id_ok="True", attempt="1"
    )
    b = a | dict(large4_state=".2", small4_state=".04")
    assert pair(a, b, "state", 1) == dict(
        seed=1, benefit=0.1, mild=0.02, baseline=0.2, candidate=0.1, zero=0.3, qualified=True
    )
    for key, value in [("attempt", "2"), ("id_ok", "False")]:
        assert not pair(a, b | {key: value}, "state", 1)["qualified"]
    with pytest.raises((ValueError, RuntimeError)):
        pair(a, b | dict(large4_zero_state=".4"), "state", 1)
