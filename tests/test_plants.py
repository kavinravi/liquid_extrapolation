import numpy as np
import pytest
import torch
from scipy.integrate import solve_ivp

from harness import TASKS, build_model, evaluation
from harness.tasks import validate_bank
from plants import DESIGNS, LAWS, advance, coefficients, installed, scores
from src.tasks import DIMS
from study.models import CLOCK


@pytest.mark.parametrize("law", LAWS)
def test_equations_and_subdivision(law):
    rng = np.random.default_rng(8201)
    for s in range(16):
        a, b = coefficients(law, s)
        if law == "lag" and s < 2:
            b = a + s * 1e-13
        y, z, u = rng.uniform(-1, 1, 3)
        m, dt = s % 2, rng.uniform(0.01, 0.64)

        def rhs(_, state):
            y, z = state
            if law == "spring":
                return a * z, a * (u - y - 2 * b * z)
            dy = b * (z - y)
            if law == "exchange":
                return dy, a * (0.35 + 1.3 * m) * (u - z) - dy / 2
            return dy, a * (1 + 0.8 * z if law == "valve" else 1) * (u - z)

        ref = solve_ivp(rhs, (0, dt), (y, z), method="DOP853", rtol=1e-12, atol=1e-14)
        end = advance(law, y, z, u, m, dt, a, b)
        part = advance(law, y, z, u, m, dt * 0.2, a, b)
        split = advance(law, *part, u, m, dt * 0.8, a, b)
        np.testing.assert_allclose(end, ref.y[:, -1], atol=3e-9, rtol=0)
        np.testing.assert_allclose(end, split, atol=3e-9, rtol=0)


def test_matched_states_commands_and_horizons():
    previous = TASKS.copy(), DIMS.copy(), CLOCK.copy(), evaluation.core_metrics
    with installed():
        assert len(TASKS) == len(DESIGNS)
        banks = {}
        for name, task in TASKS.items():
            bank = banks[name] = task.batches(67002, 16, 5)
            validate_bank(task, bank)
            for label in ("equal", "uneven"):
                x, y = bank[label]
                coarse, target = bank["longer"]
                n = task.observed
                torch.testing.assert_close(
                    x[..., n:-1], coarse[..., n:-1].repeat_interleave(2, 1)
                )
                torch.testing.assert_close(
                    x[..., -1].reshape(16, 24, 2).sum(-1), coarse[..., -1]
                )
                torch.testing.assert_close(y[:, 1::2], target)
                assert scores(y, y, y)["signal"] == 0
                changed = y.clone()
                changed[:, ::2] += 1
                assert scores(y, y, changed)["signal"] == 0
                assert ((x[..., -1] >= 0.175) & (x[..., -1] <= 0.325)).all() == (
                    label == "equal"
                )
        for law in LAWS:
            for k, (_, truth) in banks["plant_" + law + "_visible"].items():
                assert torch.equal(
                    banks["plant_" + law + "_hidden"][k][1], truth[..., :1]
                )
                if law in ("lag", "valve"):
                    assert torch.equal(
                        banks["plant_" + law + "_direct"][k][1], truth[..., 1:]
                    )
    assert previous == (TASKS, DIMS, CLOCK, evaluation.core_metrics)


def test_open_loop_cannot_read_future_sensors():
    with installed():
        task = TASKS["plant_exchange_visible"]
        net = build_model(task, "liquid", 16)
        x, _ = task.batches(71, 6)["longer"]
        y = evaluation.rollout(net, x, task.observed)
        x[:, 1:, :2] = float("nan")
        assert torch.equal(y, evaluation.rollout(net, x, task.observed))
