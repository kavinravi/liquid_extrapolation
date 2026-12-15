from functools import reduce
from itertools import product

import numpy as np
import torch
from resonance import law, simulate
from scripts.pulse_blocks import jacobian, merge, schedule, short, word


def test_pulse_free_compression():
    rng = np.random.default_rng(3)
    for eta in (0.0, 0.76):
        blocks = list(word(0.57, 1.39, eta, rng.integers(0, 2, 49)))
        first = reduce(merge, blocks)
        other = merge(reduce(merge, blocks[:23]), reduce(merge, blocks[23:]))
        h = rng.normal(size=2)
        z = h
        for m, p in blocks:
            z = m @ z / np.sqrt(1 + z @ p @ z)
        for m, p in (first, other):
            np.testing.assert_allclose(m @ h / np.sqrt(1 + h @ p @ h), z, rtol=1e-11, atol=1e-14)


def test_block_gradient_against_full_recurrence():
    d, g, eta = law(7151, True)
    for n in (1, 2, 4, 9, 22):
        p, b, modes = schedule(d, g, eta, n)
        assert np.min(abs(p)) >= d and np.max(abs(p)) <= g
        assert np.min(np.diff(b)) / np.max(np.diff(b)) >= 1 / 45
        x = np.sqrt(np.linspace(0, 1 / 256, 13) / b[-1])
        u = torch.zeros(13, n, dtype=torch.double, requires_grad=True)
        commands = u.new_zeros(13, 1 + 2 * n, 3)
        commands[:, 0, 0] = torch.tensor(x)
        commands[:, 1:, 1] = torch.tensor(modes)
        commands[:, 2::2, 0] = u
        y = simulate(commands, d, g, eta)
        grad = torch.autograd.grad(y[:, -1].sum(), u)[0]
        np.testing.assert_allclose(grad.numpy(), jacobian(p, b, x), rtol=1e-12)
        np.testing.assert_allclose(
            y[:, -1, 0].detach().numpy(), p[-1] * x / np.sqrt(1 + b[-1] * x**2), rtol=1e-12
        )


def test_short_witness_at_parameter_extrema():
    for pars in product((0.5, 0.65), (1.25, 1.5), (0.35, 1.0)):
        x, y, rounded, _ = short(*pars)
        np.testing.assert_array_equal(x[:2, 1:5], x[2:, 1:5])
        assert np.array_equal(x[2, 5:], x[3, 5:])
        assert np.sign(y[2, -1]) != np.sign(y[3, -1])
        np.testing.assert_allclose(rounded[2:, -1], y[2:, -1], rtol=1e-5)
