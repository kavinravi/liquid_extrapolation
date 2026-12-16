from itertools import product
import pytest

from scripts import endpoint_noise_summary as s


def test_one_vote_per_independent_draw_and_both_directions():
    data = {}
    for f, q, m, (n, noise) in product(s.pilot.FIELDS, (0, 5), s.pilot.METHODS, s.SETTINGS):
        value = {"split": 3.0, "ode": 0.1, "fixed": 1.03}.get(m, 1.0)
        data[f, n, noise, q, m] = {seed: (value,) for seed in s.SEEDS}
    tests, draws = s.contrast(data, s.SEEDS)
    assert len(draws) == 960 and len(tests) == 30
    for r in tests:
        assert r["direction"] == {"split": 1, "ode": -1}.get(r["control"], 0)
        if r["control"] == "split":
            assert r["wins"] == 32 and r["p_holm"] == 30 * 2**-31
            assert r["ratio"] == pytest.approx(3.0)
        if r["control"] == "narrow":
            assert r["ties"] == 32 and r["p"] == 1.0
    del data["small", s.SIZES[0], 0.01, 0, "ode"][47517]
    with pytest.raises(KeyError):
        s.contrast(data, s.SEEDS)
