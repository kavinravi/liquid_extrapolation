import numpy as np
import pytest
import torch
from scipy.integrate import solve_ivp

from exposure import Direct, evolve, installed
from harness import TASKS, build_model
from harness.plan import load_config
from harness.tasks import validate_bank
from scripts.exposure_scores import score
from src.pilot import ROOT

RULES = ("diag", "pair", "feedback", "end")


@pytest.mark.parametrize("rule", RULES)
def test_evolution_against_independent_solver(rule):
    rng = np.random.default_rng(27)
    m = rng.uniform(-1, 1, (7, 6))
    m[0, :2] = 0
    a, b = rng.uniform(0.1, 12, (2, 7, 6))
    a[0], b[0] = 0.1, 0.05
    dt = np.array([1 / 8, 1 / 32, 1 / 16, 1 / 2, 0.0003, 1 / 8, 0.25])
    params = [torch.tensor(t[None], requires_grad=True) for t in (m, a, b, dt[:, None])]
    h, y = evolve(*params, rule)
    state = np.zeros(6)
    target = []
    for center, rate, extra, step in zip(m, a, b, dt, strict=True):

        def field(_, value):
            z = value[:6]
            e = center - z
            v = rate * e
            if rule == "diag":
                v += extra * center**2 * e
            elif rule == "pair":
                v += extra * (z[[1, 0, 3, 2, 5, 4]] - z)
            else:
                v += extra * e**3
            return np.r_[v, z]

        sol = solve_ivp(
            field, (0, step), np.r_[state, np.zeros(6)], method="DOP853", rtol=3e-13, atol=2e-15
        )
        assert sol.success
        state, area = sol.y[:, -1].reshape(2, 6)
        target.append(state if rule == "end" else area / step)
    np.testing.assert_allclose(h[0].detach(), state, atol=2e-12, rtol=0)
    np.testing.assert_allclose(y[0].detach(), target, atol=2e-12, rtol=0)
    assert torch.autograd.gradcheck(lambda *v: evolve(*v, rule), tuple(params), fast_mode=True)
    split = [t.repeat_interleave(4, dim=1) for t in params]
    split[-1] = split[-1] / 4
    last, values = evolve(*split, rule)
    torch.testing.assert_close(last, h, atol=2e-14, rtol=0)
    if rule != "end":
        torch.testing.assert_close(values.view(1, 7, 4, 6).mean(2), y, atol=2e-14, rtol=0)
    zero, emitted = evolve(*params[:3], torch.zeros_like(params[-1]), rule)
    assert zero.abs().max() < 1e-14 and emitted.abs().max() < 1e-14


def test_grid_and_four_history_contrast():
    with installed():
        reference = None
        for name, task in TASKS.items():
            bank = task.batches(37, 6, 9, case_seed=7)
            validate_bank(task, bank)
            if reference is None:
                reference = bank
            for key, (x, y) in bank.items():
                assert torch.equal(reference[key][0], x)
            x, y = bank["id"]
            assert torch.equal(bank["long"][0][:, :24], x)
            torch.testing.assert_close(bank["long"][1][:, :24], y, rtol=0, atol=2e-7)
            torch.testing.assert_close(
                bank["held"][1].view(6, 24, 4).mean(-1), y[..., 0], atol=2e-7, rtol=0
            )
            u, v = bank["order"]
            projection = Direct(16, "diag", False).double()(u.double())[:, -1, 0]
            contrast = torch.tensor([1.0, -1.0, -1.0, 1.0], dtype=torch.double)
            assert abs(projection @ contrast) < 1e-14
            if name in {"exposure_abs", "exposure_cubic"}:
                assert v[:, -1, 0].double() @ contrast > 0.03


@pytest.mark.parametrize("view", ["hybrid", "direct", "mlp"])
def test_matched_initial_weights(view):
    with installed():
        cfg = load_config(ROOT / "configs/exposure_pilot.json")
        init = None
        for rule in RULES[:-1] if view == "mlp" else RULES:
            torch.manual_seed(1)
            net = build_model("exposure_linear", cfg["models"][f"{view}_{rule}"], 16)
            params = torch.nn.utils.parameters_to_vector(net.parameters())
            if init is None:
                init = params
            assert torch.equal(params, init)


def test_invalid_rule_and_width():
    with pytest.raises(ValueError):
        Direct(3, "pair", False)
    with pytest.raises(ValueError):
        Direct(4, "unknown", False)(torch.ones(1, 4, 2))


def test_exact_and_clipped_downstream_predictions():
    with installed():
        bank = TASKS["exposure_abs"].batches(33, 5)
    truth = {k: y.numpy().copy() for k, (_, y) in bank.items()}
    paths = {}
    row = score(bank, truth, paths)
    assert row["last"] == row["four_tracer"] == row["contrast_error"] == 0
    assert row["drift"] < 1e-7 and row["minus"] > 0 > row["plus"]
    truth["four"][0, :, 0] = -5
    row = score(bank, truth, paths)
    assert row["four_clip"] == 96 and row["four"] > 2
    assert row["four_worst"] >= row["four_tracer"] > 0
    assert paths["four_risk"][0] == pytest.approx(row["four_tracer"] ** 2 * 5)
