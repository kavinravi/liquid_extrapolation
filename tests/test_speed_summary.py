from scripts.speed_summary import decide


def test_both_directions_and_all_filters():
    row = dict(
        n=64,
        qualified=64,
        lift=0.3,
        baseline=0.5,
        benefit=0.2,
        wins=55,
        ties=1,
        low=0.11,
        high=0.29,
        p_holm=0.049,
    )
    assert decide(row) == 1
    for k, v in [("qualified", 63), ("wins", 32), ("benefit", 0.02), ("low", 0), ("p_holm", 0.051)]:
        assert decide(row | {k: v}) == 0
    rev = row | dict(wins=8, benefit=-0.2, low=-0.29, high=-0.11)
    assert decide(rev) == -1
    assert decide(rev | dict(wins=20, ties=12)) == 0
    assert decide(rev | dict(benefit=-0.004, lift=0.01, baseline=0.006)) == 0
