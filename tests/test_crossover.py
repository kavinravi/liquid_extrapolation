import numpy as np
import pytest
import torch
from scipy.linalg import expm

from basisfit import Basis, combine
from commission import installed
from dwell import Interval
from harness import TASKS
from scripts import crossover as c, crossover_transfer as r


@pytest.mark.parametrize("law", c.LAWS)
def test_independent_dynamics_shared_readings_and_deadlines(law):
    params = c.draws(5028, 16)
    flip, stable = c.panel(law, params)
    k, delay = c.LAWS[law]
    count = 1 + int(delay > 0)
    np.testing.assert_array_equal(flip[1][:, :count], stable[1][:, :count])
    for order, (q, p, common) in zip(c.ORDERS, (flip, stable), strict=True):
        np.testing.assert_allclose(p @ c.pulse_sum("full")[1:].T, q[:, 1:], atol=3e-15)
        a, b = c.branch(law, params, order, c.DEADLINES)
        f, s = c.branch(law, params, order, [3000])
        for col, rate, max_value in (
            (a, params[1][0], f[0, 0]),
            (b, params[0][0], s[0, 0]),
        ):
            gen = rate * (np.eye(k, k, -1) - np.eye(k))
            ref = [
                max_value * (1 - (expm(gen * (t - delay)) @ np.ones(k))[-1])
                for t in c.DEADLINES
            ]
            np.testing.assert_allclose(col[0], ref, atol=2e-13)
        assert c.floor(c.observe("tied", p, common)) == 0.5
        if delay > 0:
            assert c.floor(c.observe("one", p, common)) == 0.5
    t = np.linspace(0.01, 0.99, 100)
    cross = params[2][:, None]
    a, b = c.branch(law, params, "flip", t)
    np.testing.assert_array_equal(np.sign(a - b), np.sign(cross - t) * (t > delay))


def test_gaussian_error_from_scalar_and_twins():
    rng = np.random.default_rng(104)
    p, c0 = c.draws(5012, 6)[0:2]
    clean = np.stack([p, -p])[..., None] * c.NOISE
    truth = np.stack([c0, -c0])[..., None]
    m = np.array([[1.0]])
    e = c.error_map(m, clean, truth)
    assert e.mean() == pytest.approx(c.floor(clean))
    np.testing.assert_allclose(c.error_map(np.zeros_like(m), clean, truth), 0.5)
    trial = (clean[..., 0] + c.NOISE * rng.normal(size=(30000, 1, 6))) * np.sign(
        truth[..., 0]
    )
    np.testing.assert_allclose((trial < 0).mean(0), e[..., 0], atol=0.005)


@pytest.mark.parametrize("spec", ["swiglu", "gru", "lag", "liquid"])
@torch.inference_mode()
def test_action_difference_matches_actual_simultaneous_calibration(spec):
    torch.manual_seed(4102)
    with installed():
        task = TASKS["commission_test"]
        net = (
            (
                Interval(task, 12, cell="lag", both=True)
                if spec == "lag"
                else Basis(task, 12, spec=spec)
            )
            .eval()
            .double()
        )
        maps = r.maps(net)
        history = torch.randn(1, c.COUNT, 1, dtype=torch.float64)
        for key, k in c.PROBES.items():
            past = torch.zeros(2, k, 3, dtype=torch.float64)
            past[..., 2] = c.H
            past[:, 0, 0] = torch.tensor([1, 1 if key == "tied" else -1])
            fields = net.features(past)
            prefix = torch.cat((fields[:1], fields[1:]), 2)
            for i, (t, n) in enumerate(zip(c.DEADLINES, (1, 1, 1, 4, 8), strict=True)):
                query = torch.zeros(2, n, 3, dtype=torch.float64)
                query[..., 2] = t / n
                query[0, :, 0] = 1
                q = net.features(query)
                diff = torch.cat([q, q.flip(0)], 2)
                pred = combine(
                    prefix.expand(2, -1, -1),
                    diff,
                    history[:, :k].expand(2, -1, -1),
                    "ridge",
                )[:, -1, 0]
                assert (maps[key][i] @ history.numpy()[0, :k, 0]) == pytest.approx(
                    float(pred[0] - pred[1]), abs=1e-10
                )


def test_heldout_control_estimates_and_exact_limits():
    rows, trace = r.evaluate([5011], None)
    assert len(rows) == len(c.PROBES) * 2 * len(c.LAWS) * len(r.FIXED)
    assert all(np.isfinite(v).all() for v in trace.values())
    for a in rows:
        if a["probe"] == "tied":
            assert a["long"] == a["short"] == 0.5
        if a["probe"] == "one" or (a["law"] == "transport" and a["probe"] == "two"):
            assert a["order_floor"] == 0.5
            other = next(
                x
                for x in rows
                if x["control"] == a["control"]
                and x["order"] != a["order"]
                and x["law"] == a["law"]
                and x["probe"] == a["probe"]
            )
            assert a["long"] + other["long"] == pytest.approx(1)
        assert a["long"] >= a["assignment_floor"] - 1e-13
        assert a["split"] == pytest.approx(a["long"], abs=2e-6)


def test_contrast_count_oracles_and_gates(monkeypatch):
    from scripts import crossover_contrasts as a

    tests = list(a.cases(list(range(32))))
    assert len(tests) == len(set(tests)) == 7290
    monkeypatch.setattr(a, "SEEDS", (551, 552))
    rows, _ = r.evaluate(a.SEEDS, None)
    data = {
        (v["control"], v["case_seed"], v["law"], v["order"], v["probe"]): v
        | {"passed": 1}
        for v in rows
    }
    for m in a.FIXED:
        for laws in a.PANELS.values():
            result = a.group(data, m, laws)
            np.testing.assert_allclose(result["one_long"], 0.5)
            np.testing.assert_allclose(result["tied_short"], 0.5)
    v = a.statistics(np.full(32, 0.08), 32) | dict(
        target=0.23, reference=0.31, metric="two_long"
    )
    a.holm([v])
    assert a.direction(v) == 1
    v["qualified"] -= 1
    assert a.direction(v) == 0
