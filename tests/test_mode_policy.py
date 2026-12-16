"""Check the schedule selection with scalar arithmetic and direct stepping."""

from fractions import Fraction as F
from functools import cache

import numpy as np
import pytest

from scripts import mode_policy as plan, return_orders as ref
from switchpaths import readings, tables, decode


@cache
def setup():
    q = decode(tables()["fine"][1][:, -1].numpy()).reshape(17, 17, 2)
    a = plan.candidates(q)
    cal = plan.probe(plan.rounded_reference())
    return q, a, cal, plan.policy(a, cal)


def test_predicted_program_scores():
    q, (words, values), cal, rules = setup()
    assert len(words) >= 25
    modes = np.array([list(map(int, f"{w:032b}")) for w in words])
    y = readings(modes, np.full(modes.shape, 0.05))[:, -1]
    base = q[-1, -1].mean()
    # Half a unit of rounding per predicted endpoint. At most 33 terms.
    np.testing.assert_allclose(base + values / (2 * plan.SCALE), y, atol=3e-6, rtol=0)
    left, right = plan.integers(q, q.shape).transpose(2, 0, 1)
    for percent in range(0, 101, 5):
        # Scalar dynamic program, in contrast to batched bit codes.
        reward = percent * left + (100 - percent) * right
        rev = (100 - percent) * left + percent * right
        score = {(0, 0): 0}
        for i in ref.RANGE:
            for j in ref.RANGE:
                if i + j:
                    cand = []
                    if i:
                        cand.append(score[i - 1, j] + reward[i - 1, j] - reward[i, j])
                    if j:
                        cand.append(score[i, j - 1] + rev[j - 1, i] - rev[j, i])
                    score[i, j] = max(cand)
        assert score[16, 16] == max(values @ [percent, 100 - percent])
    for k in range(51):
        margin = F(2 * plan.ERROR, cal[0] - cal[1])
        p = [max(0, F(2 * k - 1, 100) - margin), min(1, F(2 * k + 1, 100) + margin)]
        levels = [[int(a) * w + int(b) * (1 - w) for a, b in values] for w in p]
        regrets = [[max(v) - s for s in v] for v in levels]
        assert (
            min((max(a, b), w) for (a, b), w in zip(zip(*regrets), words, strict=True))[
                1
            ]
            == rules[k]
        )


def test_interval_against_original_integer_algorithm():
    _, _, cal, orders = setup()
    result = plan.certificate(cal, orders)
    assert 0.00448 < result["lower"] / 10**18 < result["upper"] / 10**18 < 0.00449
    a, b = map(ref.table, (ref.LEFT, ref.RIGHT))
    p = np.array(
        [0, 115033, result["lower_p"], 500000, 724672, 999920, 10**6], dtype=np.int64
    )
    words = orders[[0, 3, 26, 25, 32, 48, 50]]
    for w, k, gap in zip(words, p, plan.worst(p, words), strict=True):
        u = F(int(k), plan.GRID)
        sides = [ref.one_side(a, b, u, i) for i in (0, 1)]
        for j in range(2):
            level = ref.optimize(sides[j])[0][0]
            loss = level - ref.path(sides[1 - j], f"{w:032b}")
            assert gap[j] == max(0, loss) * (plan.GRID // u.denominator)


@pytest.mark.parametrize(
    "kind", ["forward", "reverse", "blind", "edge", "narrow", "far"]
)
def test_every_report(kind):
    _, actions, cal, _ = setup()
    a, b = cal
    cal = dict(
        forward=cal,
        reverse=cal[::-1],
        blind=(a, a),
        edge=(10000000, 11000000),
        narrow=(a, a + 14),
        far=(10**10, -(10**10)),
    )[kind]
    policy = plan.policy(actions, cal)
    cert = plan.certificate(cal, policy)
    assert cert["lower"] <= cert["upper"] < 2 * 10**16
    if kind == "blind":
        assert cert["lower"] > 7099700000000000
    low, high = plan.intervals(cal, False)
    strict_lo, strict_hi = plan.intervals(cal, True)
    assert (strict_lo >= low).all() and (strict_hi <= high).all()
    L, R = plan.rounded_reference()[0]
    for p in range(0, 1000001, 10000):
        y = R + (L - R) * p / 1e6
        for err in (-0.005, -0.001, 0, 0.004, 0.005):
            word = plan.choose(float(y + err), cal, policy)
            assert ((policy == word) & (p >= low) & (p <= high)).any()
    fixed = cert["lower_bin"]
    theta = cert["lower_p"] / 1e6
    center = R + (L - R) * theta
    z = (cal[1] + (cal[0] - cal[1]) * fixed / 50) / (2 * plan.SCALE)
    actual = np.clip(z, center - 0.005, center + 0.005)
    assert plan.choose(float(actual), cal, policy) == policy[fixed]


def test_malformed():
    q, _, cal, orders = setup()
    with pytest.raises(ValueError):
        plan.candidates(q.reshape(-1, 2))
    a = q.copy()
    a[0, 0, 0] = np.inf
    with pytest.raises(ValueError):
        plan.candidates(a)
    with pytest.raises(ValueError):
        plan.certificate(cal, [0] * 51)
    with pytest.raises(ValueError):
        plan.certificate((0, 0), orders)


def test_complete_scoring_and_zero_gap():
    from scripts.mode_summary import compare, exact, LIMIT

    reference = exact()
    assert reference["upper"] < LIMIT and reference["result"] == "pass"
    assert len(reference["orders"].split()) == 51
    q, _, _, _ = setup()
    x = np.concatenate([plan.rounded_reference(), q.reshape(-1, 2), q.reshape(-1, 2)])
    blind = x.copy()
    blind[:2] = blind[:2].mean()
    trials = {("modes_return", "test", s): dict(passed=int(s != 0)) for s in range(3)}
    data = {("modes_return", s, "test"): z for s, z in enumerate([x, x, blind])}
    decisions, summary = compare(data, trials)
    assert len(decisions) == 12 and len(summary) == 4
    assert all(row["n"] == 3 and row["qualified"] == 2 for row in summary)
    assert [row["passed"] for row in summary] == [1, 2, 1, 2]
    assert [row["refuted"] for row in summary] == [1, 0, 1, 0]
    assert all(t["split_max"] == t["split_rms"] == 0 for t in trials.values())
