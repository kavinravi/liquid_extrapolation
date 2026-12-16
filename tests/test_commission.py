import numpy as np
import pytest
import torch
from scipy.linalg import expm

from commission import (
    GOALS,
    GRIDS,
    LAWS,
    decision,
    installed,
    mixed,
    orders,
    simulate,
    summary,
)
from contexts import META
from dwell import Interval
from harness import TASKS, evaluation


def test_single_training_set_and_untouched_decision_conditions():
    with installed():
        dev = TASKS["commission_dev"].batches(17, 8, 16)
        test = TASKS["commission_test"].batches(17, 8, 16)
        other = TASKS["commission_test"].batches(19, 8, 16, case_seed=17)
        assert set(dev) == {"id", "train"}
        assert set(test) == set(dev) | set(GRIDS)
        for k in dev:
            for x, y in zip(dev[k], test[k], strict=True):
                assert torch.equal(x, y)
        for k in test:
            for a, b in zip(test[k], other[k], strict=True):
                assert torch.equal(a, b) == (k != "train")
    for fn in (orders, lambda seed, n: mixed(seed, n, False)):
        with pytest.raises(ValueError):
            fn(8, 7)


def test_devices_share_all_actions_and_hidden_id_is_only_in_readings():
    bank = orders(907, 24)
    for grid, (x, y) in bank.items():
        assert x.shape[:2] == y.shape[:2]
        assert not x[:, 1:, :META].any()
        folds = 2 if grid in ("equal", "uneven") else 1
        hist = x[:, 0, :META].reshape(len(LAWS), 12, 2, 6, -1, 4)
        u = x[..., META:].reshape(len(LAWS), 12, 2, 6, 3, folds, 3)
        assert torch.equal(u[:, :, 0], u[:, :, 1])
        assert torch.equal(u, u[:1].expand_as(u))
        assert torch.equal(hist, hist[:, :, :, :1].expand_as(hist))
        controls = hist[..., [0, 1, 3]]
        assert torch.equal(controls, controls[:, :, 0:1].expand_as(controls))
        assert not torch.equal(hist[:, :, 0], hist[:, :, 1])
        assert torch.equal(u[..., 0], u[..., 0, 0].unsqueeze(-1).expand_as(u[..., 0]))
        assert not u[..., 0, 0].sum(-1).any()
        assert torch.equal(x[:, 0, :META], bank["longer"][0][:, 0, :META])
        if folds == 2:
            assert torch.equal(y[:, 1::2], bank["longer"][1])
            assert torch.equal(
                u[..., 2].sum(-1).reshape(-1, 3), bank["longer"][0][..., -1]
            )
        else:
            lo, hi = {
                "short": (0.175, 0.325),
                "longer": (0.56, 0.64),
                "extreme": (1.12, 1.28),
            }[grid]
            assert ((u[..., 2] >= lo) & (u[..., 2] <= hi)).all()


def test_new_laws_against_independent_calculation():
    p = np.array([[2.0], [2.3], [0.0], [1.7], [1.2], [1.0]])
    x = np.array([[0.3, -0.8, 0.45, 0.1]])
    m = np.array([[0, 1, 0, 1]])
    dt = np.array([[0.1, 0.17, 0.2, 0.42]])
    inputs = x, m, dt, p
    shift = 0.22
    delayed = []
    chain = []
    state = np.zeros(3)
    for i, t in enumerate(dt.cumsum(1)[0]):
        z = 0
        left = t - shift
        for u, mode, time in zip(x[0], m[0], dt[0], strict=True):
            if left <= 0:
                break
            z = u + np.exp(-2 * (0.35 + 1.3 * mode) * min(time, left)) * (z - u)
            left -= time
        delayed.append(z)
        rate = 3 * (0.65 + 0.7 * m[0, i])
        A = rate * (np.eye(3, k=-1) - np.eye(3))
        state = x[0, i] + expm(dt[0, i] * A) @ (state - x[0, i])
        chain.append(state[-1])
    np.testing.assert_allclose(simulate("delay", *inputs)[0], delayed, atol=2e-15)
    np.testing.assert_allclose(simulate("chain", *inputs)[0], chain, atol=2e-15)
    valve = simulate("valve", *inputs)
    lag = simulate("lag", x, m, dt, np.roll(p, 3, 0))
    np.testing.assert_allclose(simulate("difference", *inputs), (valve - lag) / 2)
    with pytest.raises(ValueError):
        simulate("missing", *inputs)


def test_blind_optimum_by_exhaustive_enumeration_and_wrong_calibration():
    rng = np.random.default_rng(100)
    truth = rng.standard_normal((120, 3, 1))
    blind = rng.standard_normal((10, 1, 6, 3, 1)).repeat(2, 1).reshape(truth.shape)
    r = decision(blind, truth)
    assert r["regret"] >= r["blind"] > 0
    assert r["outside"] >= r["blind_outside"] > 0
    assert r["rmse"] >= r["floor"] > 0
    assert r["regret"] == pytest.approx(r["swapped"])
    assert not r["switched"]
    best = []
    failures = []
    for pair in truth[:, -1, 0].reshape(-1, 2, 6):
        for target in GOALS:
            costs = np.abs(pair - target)

            def excess(k, a):
                return (costs[k, a] - min(costs[k])) / np.ptp(pair[k])

            loss = [[excess(k, a) for k in (0, 1)] for a in range(6)]
            best.append(min(np.mean(row) for row in loss))
            failures.append(min(np.mean(np.array(row) > 0.05) for row in loss))
    assert r["blind"] == pytest.approx(np.mean(best))
    assert r["blind_outside"] == pytest.approx(np.mean(failures))
    exact = decision(truth, truth)
    assert not exact["regret"] and not exact["missed"]
    assert exact["swapped"] > 0
    tied = decision(blind, np.zeros_like(truth))
    assert tied["tied"] == 1 and not tied["regret"]
    with pytest.raises(ValueError):
        decision(truth[:8], truth[:8])
    with pytest.raises(ValueError):
        decision(blind, np.full_like(truth, np.inf))


def test_true_held_endpoints_only_and_causal_adapter():
    with installed():
        task = TASKS["commission_test"]
        bank = task.batches(11, 4, 8)
        model = Interval(task, 12, cell="warp", rates="command")
        evaluation.check_training(model, task, bank["train"][0])
        evaluation.probe_bank(model, task, bank, "cpu")
        result = evaluation.evaluate(model, task, bank=bank)
        for k in LAWS:
            match = result.metrics[k + "_longer"]["rmse"]
            assert result.metrics[k + "_uneven"]["rmse"] == pytest.approx(
                match, abs=1e-5
            )
        truth = {k: y.numpy() for k, (_, y) in bank.items() if k != "train"}
        forecasts = {k: v.copy() for k, v in truth.items()}
        forecasts["equal"][:, ::2] += 5
        assert not summary(forecasts, truth)["equal"]["regret"]
        truth["equal"][:, 1::2] += 1
        with pytest.raises(ValueError, match="readings"):
            summary(forecasts, truth)


def test_control_predictions_depend_only_on_their_own_history_and_commands():
    from scripts.commission_controls import forecast
    from scripts.context_controls import candidates

    bank = orders(902, 6)
    bank["id"] = mixed(902, 6, False)
    inputs = {k: x.numpy() for k, (x, _) in bank.items()}
    forecasts, trace = forecast(inputs)
    for row in (0, 6, 23):
        x = inputs["longer"][row]
        hist = x[0, :META].reshape(-1, 4)
        bank = candidates("dictionary", hist[:, [0, 1, 3]][None])
        i = ((bank - hist[:, 2]) ** 2).mean(-1).argmin()
        pred = candidates("dictionary", x[None, :, META:])[0, i]
        np.testing.assert_allclose(pred, forecasts["dictionary"]["longer"][row, :, 0])
    np.testing.assert_allclose(trace["short_prior"].sum(-1), 1)
    new = {k: v.copy() for k, v in inputs.items()}
    for v in new.values():
        v[1:, 0, 2:META:4] *= -1
    changed, _ = forecast(new)
    for key, model in forecasts.items():
        for grid in GRIDS:
            np.testing.assert_allclose(
                changed[key][grid][0], model[grid][0], atol=1e-14
            )
        np.testing.assert_allclose(model["uneven"][:, 1::2], model["longer"], atol=1e-8)


def test_physical_controls_reproduce_forecasts_and_coefficient_arrays(
    tmp_path, monkeypatch
):
    from scripts import commission_controls as c

    monkeypatch.setattr(c, "EVAL", 6)
    with installed():
        expected = c.run(841, tmp_path, True)
        assert c.run(841, tmp_path, False) == expected
        with pytest.raises(FileExistsError):
            c.run(841, tmp_path, True)
