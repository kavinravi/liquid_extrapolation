"""Cross-check the proof using state transitions and exact changes in input."""

from itertools import product

import numpy as np
import pytest

from plants import advance
from scripts.transient_bound import (
    BIAS,
    COMMANDS,
    DEVICES,
    SCALE,
    UNITS,
    WEIGHTS,
    coefficients,
    proof,
)


def simulate(a, b, u, dt):
    y = z = 0
    history = []
    for command, step in zip(u, dt, strict=True):
        y, z = advance("lag", y, z, command, 0, step, a, b)
        history.append(np.where(b, y, z))
    return np.stack(history, axis=-1)


def test_coverage_and_terminal_forecast():
    result = proof()
    assert result["three_unknown"] > 0.1185 * SCALE
    assert result["four_unknown"]["upper"] < 0.048 * SCALE
    assert coefficients() == (84516015, -181714290, 40846000, 145541000, -100000000)
    a, b = np.meshgrid(np.linspace(0.4, 6, 561), np.r_[0, np.linspace(1, 3.6, 261)])
    panel = simulate(a, b, np.array(COMMANDS) / 1000, [0.325] * 4)
    target = simulate(a, b, [1], [2.4])[..., 0]
    err = (panel @ WEIGHTS + BIAS) / UNITS - target
    bound = np.max(np.abs(err)) + 0.005 * sum(WEIGHTS) / UNITS
    assert 0.047 < bound <= result["four_unknown"]["upper"] / SCALE
    assert panel[..., 3].min() > 0.095 and np.ptp(panel[..., 3]) / 2 < 0.085

    extremes = [np.unravel_index(f(err), err.shape) for f in (np.argmax, np.argmin)]
    x, y = extremes
    for gain, inputs, truth in [
        (1, panel[x], target[x]),
        (0, (panel[x] - panel[y]) / 2, (target[x] - target[y]) / 2),
    ]:
        for signs in product([-0.005, 0.005], repeat=4):
            z = inputs + signs
            inferred = int(z[-1] > 0.09)
            pred = (z @ WEIGHTS + BIAS * inferred) / UNITS
            assert inferred == gain and abs(pred - truth) < 0.048


@pytest.mark.parametrize("n,threshold", [(3, 0.0516), (4, 0.0301)])
def test_lower_bound_devices(n, threshold):
    rng = np.random.default_rng(16613)
    commands = rng.choice([-1, 1], (n, 8192))
    times = rng.uniform(0, 0.325, size=commands.shape)

    def run(mixture, u, dt):
        assert sum(m for m, a, b in mixture) == 100000
        assert all(
            m > 0 and 400 <= a <= 6000 and (not b or 1000 <= b <= 3600)
            for m, a, b in mixture
        )
        return sum(
            simulate(a / 1000, b / 1000, u, dt) * m / 100000 for m, a, b in mixture
        )

    p, q = DEVICES[n]
    diff = run(p, commands, times) - run(q, commands, times)
    assert abs(diff).max() < 0.01
    gap = run(p, [1], [2.4]) - run(q, [1], [2.4])
    assert gap[0] / 2 > threshold
