"""Build a shared exterior that distinguishes two binary32 pulse pairs."""

import math

import numpy as np
import torch
from scipy.optimize import least_squares

from extension.flow import STEP
from resonance import simulate
from scripts.pulse_reference import identify

GRID = 2**19
LEVELS = (4, 9, 14, 19)


def distinguish(params, blocks):
    """Two rows per example, each with two integer coordinates on the fixed pulse grid."""
    if (
        blocks.ndim != 3
        or blocks.shape[1:] != (2, 2)
        or len(blocks) == 0
        or blocks.dtype.kind != "i"
        or not ((blocks >= -40000) & (blocks <= 40000)).all()
        or np.any((blocks[:, 0] == blocks[:, 1]).all(-1))
    ):
        raise ValueError("Expected pairs of distinct internal blocks on the prescribed grid")
    d, g, eta = params
    if not (0.5 <= d <= 0.65 and 1.25 <= g <= 1.5 and 0.35 <= eta <= 1):
        raise ValueError("Unknown system")
    hi = eta * math.sqrt(g / d) * (1 + g)
    lo = eta * math.sqrt(d / g) * (1 + d)
    initial = float(np.float32(0.4 / math.sqrt(g**2 - 0.16 * hi)))

    def grow(x):
        return -g * x / np.sqrt(1 + hi * x**2)

    def middle(x):
        return grow(grow(x) + blocks[:, :, 0] / GRID) + blocks[:, :, 1] / GRID

    a, b = middle(0.0), middle(initial)
    use = abs(b[:, 0] - b[:, 1]) > abs(a[:, 0] - a[:, 1])
    m = np.where(use[:, None], b, a)
    q = -d * m / np.sqrt(1 + lo * m**2)
    pulse = (-q.mean(1)).astype(np.float32)
    next_q = grow(q + pulse[:, None])
    final_pulse = (-next_q.mean(1)).astype(np.float32)
    x = np.zeros((len(blocks), 2, 189, 3), np.float32)
    x[..., 2] = STEP
    x[:, :, 1:5:2, 1] = 1
    x[:, :, 7::2, 1] = 1
    x[:, :, 0, 0] = (initial * use)[:, None]
    x[:, :, 2:5:2, 0] = blocks / GRID
    x[:, :, 6, 0] = pulse[:, None]
    x[:, :, 8, 0] = final_pulse[:, None]
    commands = torch.from_numpy(np.concatenate((x[:, 0], x[:, 1])))
    y = simulate(commands.double(), *params).float()
    z, w = y.chunk(2, 0)
    if not (
        commands[..., 0].abs().max() <= 0.6
        and y[:, 8, 0].abs().min() > 3.7e-9
        and y[:, -1, 0].abs().min() > 1 / 3
        and (z[:, -1, 0] * w[:, -1, 0] < 0).all()
    ):
        raise ArithmeticError("Separation check failed")
    np.testing.assert_allclose(y[:, 4, 0].double().numpy(), m.T.flatten(), atol=4e-8)
    return commands, y


def examples(seed, k, n=32):
    if k not in LEVELS or n < 1:
        raise ValueError("Unknown grid or sample count")
    rng = np.random.default_rng(1_830_000_000 + seed)
    choices = np.array([[1, 0], [0, 1], [1, 1], [1, -1]], dtype=np.int64)
    directions = choices[np.arange(n) % 4] * rng.choice([-1, 1], (n, 1))
    step = directions * (GRID >> k)
    start = rng.integers(np.maximum(-40000, -40000 - step), np.minimum(40000, 40000 - step) + 1)
    return np.stack((start, start + step), axis=1)


def calibrate(x, y):
    """Only the third training label and the first three commands. No direct state supervision."""
    start, _, _ = identify(x, y)
    z = x[:, :3].double().numpy()
    selected = abs(z[:, 0, 0]) >= 0.2
    p, q, u = z[selected, :, 0].T
    a, b = z[selected, 1:, 1].T - 0.5
    obs = y[selected, 2, 0].numpy()
    if obs.dtype != np.float32:
        raise ValueError("The rounding-based weights require single-precision labels")
    spacing = np.maximum(np.spacing(abs(obs)).astype(float), 1e-15)
    fits = {"regression": start}
    for method, weight in [("direct", 1), ("weighted", spacing)]:

        def residual(values, scale=weight):
            d, g, eta = values
            h, s = (g / d) ** a, (g / d) ** b
            c = d * h / s
            rad = (1 + eta * h * p**2) * (1 + eta * s * q**2) + eta * h * c * p**2
            return (u - c * p / np.sqrt(rad) - obs) / scale

        result = least_squares(
            residual, start, jac="cs", bounds=(1e-9, np.inf), ftol=1e-13, xtol=1e-13, gtol=1e-13
        )
        if not result.success or np.linalg.matrix_rank(result.jac) != 3:
            raise ArithmeticError("Failed to identify three parameters")
        fits[method] = tuple(map(float, result.x))
    return fits
