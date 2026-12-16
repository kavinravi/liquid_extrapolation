import numpy as np
import pytest

from scripts import readout_noisy as study, readout_noisy_summary as stats


def test_observations_and_budget():
    a, b, epsilon, _, test = study.sample(192)
    blind = None
    for binary in (True, False):
        for sign in (-1, 1):
            law = study.law(192, 0.0, binary, sign)
            param, coef, d = study.known(law)
            _, y, tables = study.measurements(a, b, epsilon, law)
            if blind is None:
                blind = y
            np.testing.assert_array_equal(blind, y)
            for h, m in study.designs():
                data = study.choose(a, y, tables, h, m)
                assert len(data[0]) == study.SIZE and np.count_nonzero(data[3]) == m
                mu, x, _ = study.s.model(*data[:4], d, param)
                np.testing.assert_allclose(mu + x @ coef + epsilon[0], data[-1], rtol=0, atol=3e-14)
            output, traces = study.compare(data, test, binary, param, param, coef)
            assert set(output) == set(study.BINARY if binary else study.REAL)
            assert all(np.isfinite(z).all() for z in traces.values())


def test_complete_family_and_decision_rules():
    assert len(set(stats.contrasts())) == 32
    assert len(set(stats.CASES)) == 95
    data = {}
    for seed in range(24):
        panel = {}
        for kind, roster in ((True, study.BINARY), (False, study.REAL)):
            for design in stats.CASES:
                for method in roster:
                    cost = 0.1 if method == "profile" else 0.3
                    panel[kind, design, method] = dict(mse=cost, speed=1 - cost)
        data[seed] = panel
    tests, draws = stats.compare(data, range(24))
    assert len(draws) == 24 * 64 and len(stats.summaries(data)) == 950
    for row in tests:
        if row["design"] != "all":
            assert row["ties"] == 24 and row["direction"] == 0
        elif row["model"] == "profile":
            assert row["direction"] == (1 if row["metric"] == "mse" else -1)
    with pytest.raises(ValueError, match="Missing"):
        stats.compare(data, range(25))


def test_sign_decision_needs_majority_including_ties():
    row = dict(
        n=96,
        benefit=-1.0,
        candidate=2.0,
        baseline=1.0,
        low=-1.1,
        high=-0.9,
        p_holm=0.05,
        ties=40,
        wins=8,
    )
    assert stats.decision(row) == 0
    assert stats.decision(row | dict(ties=39)) == -1
    assert stats.decision(row | dict(ties=39, benefit=-0.19)) == 0
    assert stats.decision(row | dict(ties=39, p_holm=0.050001)) == 0
