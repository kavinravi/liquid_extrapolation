import numpy as np
import pytest

import curves as c
from scripts import curves_design as d


def values(system, n):
    k, idx = np.indices((4, n))
    return system.field(k, idx * (2 * np.pi / n))


def test_complement_parallel_axes_and_norms():
    x = np.vstack([np.eye(5), -np.eye(5), d.unit(np.arange(15.0).reshape(3, 5))])
    basis = d.complement(x)
    np.testing.assert_allclose(basis @ x[..., None], 0, atol=1e-14)
    np.testing.assert_allclose(
        basis @ basis.transpose(0, 2, 1), np.tile(np.eye(4), (len(x), 1, 1)), atol=2e-14
    )


@pytest.mark.parametrize("law", c.LAWS)
def test_exact_recovery_without_noise(law):
    system = c.system(62881, law)
    labels = tokens = 0

    def ask(x, r):
        nonlocal labels, tokens
        assert np.all(np.linalg.norm(x[:, :, 6:11], axis=-1) < 3 + 1e-12)
        assert np.all(r >= 1)
        labels += r.sum()
        tokens += r.sum() * x.shape[1]
        return c.observe(x, system)

    for cap, policy in ((0, "base"), (4, "single"), (4, "repeat"), (4, "stretch")):
        labels = tokens = 0
        axes, history = d.estimate(ask, 62881, 32, 32768, cap, policy)
        assert labels == 32768
        assert tokens == (32768 if policy in ("base", "single") else 32768 + 6 * 6084)
        np.testing.assert_array_equal(axes, system.axes)
        np.testing.assert_allclose(
            history, np.broadcast_to(values(system, 32), history.shape), atol=1e-13, rtol=0
        )


def test_nominal_amplification_is_measured():
    sys = c.system(62883, "circle")
    v = values(sys, 16)
    normal = d.complement(v)[..., 0, :]
    value = d.unit(v + 1e-7 * normal)
    for policy, nominal in (("stretch", [1, 3, 10, 33]), ("repeat", [1, 2, 3, 4])):
        for steps, expected in enumerate(nominal, 1):
            x, gain = d.probes(sys.axes, value, steps, policy)
            assert gain == expected
            response = c.observe(x, sys)
            changes = (response[::2] - response[1::2]) / (2 * np.sqrt(2) * 3 * gain)
            exact = (v[..., None, :] * d.complement(value)).sum(-1)
            np.testing.assert_allclose(changes, exact.ravel(), atol=3e-15, rtol=0)


def test_periodic_interpolant_mixed_queries_and_derivatives():
    sys = c.system(62885, "ripple")
    v = values(sys, 128)
    k, idx = np.indices((4, 128)).reshape(2, -1)
    x = 4 * np.pi + idx * (2 * np.pi / 128)
    np.testing.assert_allclose(d.interpolate(v, k, x), v[k, idx], atol=4e-15)
    x -= 0.013
    eps = 2e-7
    diff = (d.interpolate(v, k, x + eps) - d.interpolate(v, k, x - eps)) / (2 * eps)
    np.testing.assert_allclose(diff, d.interpolate(v, k, x, True), atol=2e-8, rtol=1e-9)
    sys = c.system(62885, "circle")
    inputs = c.generate(62885, False, 256, 6, 3)
    for length, p in d.forecast(inputs, sys.axes, values(sys, 2048), (1, 4, 6), np.longdouble):
        truth = c.observe(c.prefix(inputs, length), sys, np.longdouble)
        np.testing.assert_allclose(p, truth, rtol=0, atol=2e-7)


def test_budget_validation():
    with pytest.raises(ValueError, match="Insufficient"):
        d.counts(3, 2, np.random.default_rng(0))


def test_scalar_budget_and_every_recorded_measurement():
    from scripts import curves_active as a

    seed = 62882
    system = c.system(seed, "loops")
    noise = c.mixing.noise(seed, max(a.NODES))
    assert len(set(a.designs())) == 76
    tokens = {}
    for budget, n, cap, policy in a.designs():
        _, states, cost, raw = a.fit(system, seed, budget, n, cap, policy, noise)
        assert np.allclose(np.linalg.norm(states, axis=-1), 1)
        length = start = 0
        for _ in range(cap + 2):
            prefix = f"at_{start}_"
            reset, pulse, symbol, query, counts, clean, readings = (
                raw[prefix + k]
                for k in ("reset", "pulse", "symbol", "query", "counts", "clean", "readings")
            )
            x = d.experiments(symbol, reset, pulse, query[:, :2].argmax(1))
            np.testing.assert_array_equal(x[:, -1, 11:14], query)
            np.testing.assert_array_equal(c.observe(x, system), clean)
            np.testing.assert_array_equal(
                readings, np.repeat(clean, counts) + noise[start : start + len(readings)]
            )
            length += x.shape[1] * len(readings)
            start += len(readings)
        assert start == budget and length == cost and cost <= 4 * budget
        if policy == "repeat":
            tokens[budget, n, cap] = cost
        elif policy == "stretch":
            assert cost == tokens[budget, n, cap]
        else:
            assert cost == budget


def test_reference_on_negative_angles_and_barriers():
    from scripts import curves_active_precision as check

    sys = c.system(62886, "loops")
    x = c.generate(62886, False, 8, 8, 3)
    x[0, 0, :2] = 0
    times = (1, 2, 4, 8)
    table = values(sys, 64)
    pred = dict(d.forecast(x, sys.axes, table, times, np.longdouble))
    converted = np.frompyfunc(check.decimal, 1, 1)(table)
    for i, word in enumerate(x):
        truths = dict(check.reference(word, sys.axes, converted, times, 65))
        assert truths == dict(check.reference(word, sys.axes, converted, times, 105))
        for t in times:
            assert abs(truths[t] - pred[t][i]) < 1e-14


def test_horizon_gates_and_pairs():
    from scripts import curves_active_summary as s

    roster = list(s.pairs())
    assert len(set(map(frozenset, roster))) == len(roster) == 134
    row = dict(truth_gap=0.0, gap_id=0.0, eligible=True, gap_mixed=1e-3, gap_m48=1e-8)
    assert all(s.qualifies(row, k) for k in ("field", "response_id", "id", "m48"))
    assert not any(s.qualifies(row, k) for k in ("mixed", "response_mixed", "margin"))
    row["eligible"] = False
    assert s.qualifies(row, "id") and not s.qualifies(row, "m48")
