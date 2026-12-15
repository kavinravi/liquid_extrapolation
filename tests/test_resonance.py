import math

import numpy as np
import pytest
import torch
from scipy.integrate import solve_ivp

from harness import get_task
from harness.tasks import validate_bank
from resonance import CASES, installed, law, pulse, simulate, terminal


@pytest.mark.parametrize("nonlinear", [False, True])
def test_exact_kicks_and_hidden_energy(nonlinear):
    d, g, eta = law(6399, nonlinear)
    alpha = -0.5 * math.log(d)
    beta = eta * alpha / (1 - d)
    with installed():
        t = get_task(CASES[nonlinear])
        bank = t.batches(6399, 32, 16)
        validate_bank(t, bank)
    x, y = bank["train"]
    state = np.zeros(2)

    def field(t, z):
        return -(alpha + beta * (z @ z)) * z + math.pi / 2 * np.array([z[1], -z[0]])

    for i, (drive, m, _) in enumerate(x[4].tolist()):
        scale = (g / d) ** ((m - 0.5) / 2)
        transform = np.array([scale, 1 / scale])
        z = state * transform
        end = solve_ivp(field, (0, 1), z, atol=1e-12, rtol=1e-10).y[:, -1]
        assert np.linalg.norm(end) <= np.linalg.norm(z) * math.sqrt(d) + 1e-10
        state = end / transform
        state[0] += drive
        assert abs(y[4, i, 0].item() - state[0]) < 2e-7
    for n in [1, 2, 5, 17, 32, 48, 128]:
        h = torch.linspace(0.2, 0.55, 15, dtype=torch.double)
        x = pulse(h, g, n)
        y = simulate(x, d, g, eta)
        torch.testing.assert_close(
            y[: len(h), -1, 0], terminal(h, d, g, eta, n), rtol=1e-11, atol=1e-12
        )
        assert y.abs().max() <= 0.5500000001 and y[:, -1].abs().min() > 0.1
        assert torch.equal(x[:15, 1:], x[15:, 1:])
        rev = simulate(pulse(h, g, n, True), d, g, eta)
        assert rev[:, -1].abs().max() <= 0.55 * (d / g) ** (2 * n) * (1 + 1e-10)
