"""Independent checks of matched observations, sampling and intervention."""

import json
from itertools import product

import numpy as np
import pytest
import torch

from harness import build_model
from plants import coefficients, advance, LAWS
from scheduling import installed
from scripts import history_probe as probe, history_contrasts as stats
from scripts.history_controls import controls
from scripts.history_transfer import simulate
from src.pilot import ROOT


@pytest.mark.parametrize("law,tail", product(LAWS, (0, 1)))
def test_reflected_histories_preserve_the_sensor_and_current_input(law, tail):
    seed = 712111
    case = probe.pairs(law, seed, tail, 12)
    x, y, w = (case[k] for k in ("x", "truth", "weights"))
    assert x.dtype == np.float64 and y.shape == (2, 12, 2, 2)
    np.testing.assert_array_equal(x[:, :, :, 0, -1], x[:, :, :, 1, -1])
    for g in range(2):
        a, b = coefficients(law, seed)
        Y = Z = np.zeros((12, 2, 2))
        for j in range(9):
            row = x[g, ..., j, :]
            np.testing.assert_allclose(row[..., 0], Y, atol=2e-13)
            if j == 8:
                np.testing.assert_allclose(Z[:, 0], case["actuator"], atol=1e-12)
            Y, Z = advance(
                law,
                Y,
                Z,
                row[..., 1],
                row[..., 2] if law == "exchange" else 0,
                row[..., -1],
                a,
                b,
            )
        np.testing.assert_allclose(y[g], Y, atol=2e-13)
    different = np.max(abs(x[0, :, 0, 0, :, 1] - x[0, :, 0, 1, :, 1]), axis=0) > 1e-12
    np.testing.assert_array_equal(np.flatnonzero(different), [6 - tail, 7 - tail])
    np.testing.assert_allclose(w.sum(1), 1, atol=1e-15)
    if law != "valve":
        np.testing.assert_array_equal(w, 0.5)
    assert np.std(case["actuator"][:, 0] - case["actuator"][:, 1]) > 0.001
    np.testing.assert_allclose(
        (x[0, ..., -1, -1] - 0.175) / 0.15, (x[1, ..., -1, -1] - 0.56) / 0.08
    )


def test_nonuniform_weight_and_reflection_are_reversible():
    # Monotone artificial response with derivatives 1 and exp(drive).
    def step(state, drive, j):
        return ((drive if j == -2 else state[0] + np.exp(drive)), 0)

    commands = np.random.default_rng(46).uniform(-1, 1, (1024, 2))
    alt, w = probe.reflect(step, (0, 0), commands)
    orig, reverse = probe.reflect(step, (0, 0), alt)
    np.testing.assert_allclose(orig, commands, atol=1e-13)
    np.testing.assert_allclose(w, reverse[:, ::-1], atol=1e-13)
    np.testing.assert_allclose(
        w[:, 0] / w[:, 1], np.exp(alt[:, 1] - commands[:, 1]), atol=1e-13
    )
    assert ((alt >= -1) & (alt <= 1)).all()


def test_all_grafts_and_swiglu_swap_control():
    specs = json.loads((ROOT / "configs/schedule_confirm_a.json").read_text())["models"]
    plan = list(stats.tests(tuple(specs)))
    assert len(plan) == len(set(plan)) == 4944
    case = probe.pairs("lag", 712111, 0, 4)
    with installed():
        for name, spec in specs.items():
            torch.manual_seed(812)
            net = build_model("schedule_lag_hidden", spec, 32).eval().double()
            rows, p, mixed = simulate(net, case)
            assert len(rows) == 2
            if name == "swiglu":
                np.testing.assert_array_equal(p, mixed)
            else:
                assert np.max(abs(p - mixed)) > 1e-10
            original = net(torch.from_numpy(case["x"]).flatten(0, 3))[:, -1, 0]
            np.testing.assert_array_equal(p, original.detach().numpy().reshape(p.shape))
            for r in rows:
                assert r["slope"] == pytest.approx(r["recurrent"] + r["attention"])
                assert r["relative"] ** 2 == pytest.approx(
                    r["common"] ** 2 + r["contrast"] ** 2
                )
    x = case["x"].copy()
    x[0, 1, 0, 1, -1, 0] += 0.001
    with pytest.raises(ValueError, match="Mismatched queries"):
        probe.forecasts(net, x)


def test_swap_matches_explicit_exchange_of_gru_initial_states():
    case = probe.pairs("spring", 49222, 1, 7)
    with installed(), torch.inference_mode():
        net = build_model("schedule_spring_hidden", "gru", 32).double().eval()
        _, mixed = probe.forecasts(net, case["x"])
        x = torch.from_numpy(case["x"]).flatten(0, 3)
        store = []

        def capture(module, args, result):
            store.extend([args[0], result])

        with net.last.sub_norm.register_forward_hook(capture):
            net(x)
        residual, tokens = store
        _, h = net.last.sub(tokens[:, :-1])
        partners = h.unflatten(1, (-1, 2)).flip(2).flatten(1, 2)
        change, _ = net.last.sub(tokens[:, -1:], partners)
        target = (
            x[:, -1, 0] + x[:, -1, -1] * net.head(residual[:, -1:] + change)[:, 0, 0]
        )
        np.testing.assert_allclose(
            mixed.ravel(), target.numpy(), rtol=1e-12, atol=1e-12
        )


def test_swap_of_each_two_stage_prefix_within_blocks():
    case = probe.pairs("exchange", 32120, 1, 4)
    with installed(), torch.inference_mode():
        spec = dict(
            factory="hybrids.cells:hybrid",
            kwargs=dict(kind="TwoStage", placement="both"),
        )
        net = build_model("schedule_exchange_hidden", spec, 32).double().eval()
        _, mixed = probe.forecasts(net, case["x"])

        # Independent construction. Re-run the cousin's prefix with our current input.
        def transposed(cell, args, value):
            inputs, t = args
            result = []
            for i in range(len(inputs)):
                joined = torch.cat((inputs[i ^ 1, :-1], inputs[i, -1:]), dim=0)
                out = cell.forward(joined[None], t[i : i + 1])
                result.append(torch.cat((value[i, :-1], out[0, -1:])))
            return torch.stack(result)

        with (
            net.first.sub.register_forward_hook(transposed),
            net.last.sub.register_forward_hook(transposed),
        ):
            expected = net(torch.from_numpy(case["x"]).flatten(0, 3))[:, -1, 0]
        np.testing.assert_allclose(
            mixed.ravel(), expected.numpy(), atol=1e-12, rtol=1e-12
        )


def test_blind_bounds_and_perfect_contrast():
    y = np.array([[[0.0, 2.0], [1.0, 0.0]]])
    w = np.array([[0.4, 0.6]])
    origin = np.zeros(1)
    q = probe.measure(y, w, origin, y, y[..., ::-1])
    assert q["slope"] == q["recurrent"] == 1 and q["attention"] == 0
    assert q["regret"] == q["relative"] == 0
    assert q["blind_regret"] == q["blind_error"] == 0.4
    shared = np.broadcast_to((w[:, None] * y).sum(-1, keepdims=True), y.shape)
    z = probe.measure(y, w, origin, shared)
    assert z["contrast"] == pytest.approx(1) and z["relative"] == pytest.approx(1)
    with pytest.raises(ValueError, match="No response contrast"):
        probe.measure(shared, w, origin, y)
    with pytest.raises(ValueError, match="Bad prediction"):
        probe.measure(y, w * 0, origin, y)


def test_equation_control_and_shared_drive_ceiling():
    case = probe.pairs("lag", 34514, 1, 32)
    a, b = coefficients("lag", 34514)
    rows, _ = controls(case, np.zeros((2, 45)), np.array([[a * b, a + b]]))
    for r in rows:
        if r["model"] == "last":
            assert r["regret"] + 1e-13 >= r["blind_regret"]
            assert r["wrong"] + 1e-13 >= r["blind_error"]
        if r["model"] == "equation":
            assert r["relative"] < 1e-10
            assert r["slope"] == pytest.approx(1)


def test_confirmatory_thresholds_and_gates():
    r = dict(
        metric="regret",
        target=0.004,
        reference=0.005,
        n=32,
        qualified=32,
        benefit=0.001,
        wins=31,
        ties=0,
        low=0.0006,
        high=0.0014,
        p_holm=0.02,
    )
    assert stats.decision(r) == 1
    assert stats.decision(r | dict(benefit=0.00048)) == 0
    assert stats.decision(r | dict(qualified=31)) == 0
    assert stats.decision(r | dict(p_holm=0.06)) == 0
    assert (
        stats.decision(r | dict(benefit=-0.001, wins=1, low=-0.0014, high=-0.0006))
        == -1
    )
