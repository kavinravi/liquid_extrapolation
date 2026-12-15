import math

import numpy as np
import torch
from scipy.integrate import solve_ivp

from deformations import installed, law
from harness import TASKS
from harness.tasks import validate_bank


def test_pairs_and_sensor():
    with installed():
        banks = {k: t.batches(5333, 8, 16) for k, t in TASKS.items()}
        for k, bank in banks.items():
            validate_bank(TASKS[k], bank)
            assert torch.equal(bank["inside_low"][1], bank["inside_high"][1])
            assert torch.equal(bank["double_low"][1], bank["double_high"][1])
            assert not torch.equal(bank["half_low"][1], bank["half_high"][1])
            assert torch.equal(bank["train"][0][..., 2:], banks["plain_low"]["train"][0][..., 2:])
            assert torch.equal(bank["train"][1][:, :-1], bank["train"][0][:, 1:, :2])
        a, b = law(5333)["shear"]
        for branch in ("high", "low"):
            for key, (_, obs) in banks["sensor_" + branch].items():
                x, y = obs.double().unbind(-1)
                q = x - b * torch.sin(1.7 * y)
                v = y - a * torch.tanh(2 * q)
                torch.testing.assert_close(
                    torch.stack((q, v), -1).float(),
                    banks["plain_" + branch][key][1],
                    atol=1e-6,
                    rtol=0,
                )


def test_exact_twist_solution_against_independent_solver():
    with installed():
        task = TASKS["twist_high"]
        x, y = task.batches(5339, 4)["id"]
    p = law(5339)
    z = np.zeros(2)
    for point, label in zip(x[0], y[0], strict=True):
        _, _, u, m, t = point.tolist()
        m = int(m)
        center = float(p["gain"][m]) * u
        rate, omega, k = float(p["rate"][m]), float(p["omega"][m]) + math.tau, float(p["twist"])

        def rhs(_, state):
            q, v = state
            q = q - center
            w = omega + k * (q * q + v * v)
            return [-rate * q - w * v, w * q - rate * v]

        sol = solve_ivp(rhs, (0, t / task.dt_scale), z, method="DOP853", atol=1e-12, rtol=1e-12)
        assert sol.success
        z = sol.y[:, -1]
        np.testing.assert_allclose(z, label.numpy(), rtol=0, atol=1e-6)
