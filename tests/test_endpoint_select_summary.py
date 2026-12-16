import math
import pytest

from scripts import endpoint_select_summary as s


def test_predeclared_pairs_are_distinct_and_exclude_the_extra_time():
    assert len(set(s.COMPARISONS)) == 11
    assert len(set(s.DIRECT_PAIRS)) == 10
    assert not set(s.DIRECT_RULES).intersection(s.ARMS)
    assert all(a == s.DIRECT and b in (*s.DIRECT_RULES, *s.ARMS) for a, b in s.DIRECT_PAIRS)
    assert not set(s.SEEDS).intersection(s.prior.SEEDS)
    assert s.MAIN in s.RULES and s.PAIR in s.RULES and s.RAW in s.RULES
    losses = {}
    for seed in s.SEEDS:
        for k in s.CASES:
            losses[seed, k, s.MAIN] = 1000 if k[-1] == 6 else 1
            losses[seed, k, s.PAIR] = 2
            losses[seed, k, s.RAW] = 2
    tests, draws = s.comparisons(losses, s.SEEDS, [(s.MAIN, s.PAIR), (s.PAIR, s.RAW)])
    assert len(draws) == 64 and tests[0]["direction"] == 1 and tests[1]["ties"] == 32
    assert tests[0]["ratio"] == pytest.approx(2) and tests[0]["p_holm"] == 2**-30
    del losses[s.SEEDS[0], s.CASES[0], s.MAIN]
    with pytest.raises(KeyError):
        s.comparisons(losses, s.SEEDS, [(s.MAIN, s.PAIR)])


def test_regret_counts_equal_loss_even_with_different_choice():
    data = [(2, 3, "shared", True, 2, "narrow"), (8, 8, "drift", False, 2, "shared")]
    (a,) = s.aggregate({("all", 0, s.MAIN): data})
    assert a["regret"] == 2 and a["maximum"] == 4 and a["clipped"] == 1
    assert a["matches"] == 1 and a["same_method"] == 0
    assert a["adjusted_over_raw"] == pytest.approx(math.sqrt(2 / 3))
    assert a["chose_shared"] == a["chose_drift"] == 1
