import torch
import numpy as np
import mpmath as mp
import pytest

from phasecorrect.iterate import Propagation
from interference import simulate
from scripts.cartesian import loop, full_case, reference, direct, constants, phi


@pytest.mark.parametrize("m", [7, 10, 15])
def test_full_state_and_projected_cartesian(m):
    with mp.workdps(110):
        t = mp.mpf(1) / 4
        delta, alpha, e = loop(m, t)
        rows, raw = full_case(m, t)
    x = torch.zeros((1, m + 3, 6), dtype=torch.double)
    x[:, 0, 1] = float(alpha) * 2 / np.pi
    x[:, 3::2, 3] = 1
    x[..., 4:] = 1
    x[:, :3, 5] = np.arccos(float(e)) * 2 / np.pi
    beta = torch.tensor([0.5, 0.0, 0.0], dtype=x.dtype)

    def unpack(k):
        v = raw[k].astype(float)
        return v[..., 0] + 1j * v[..., 1]

    truth = simulate(x.numpy(), (beta.numpy(), 0))[2]
    np.testing.assert_allclose(unpack("truth")[1:], truth[0], rtol=0, atol=1e-11)
    op = Propagation(x, beta.expand(*x.shape[:2], 3))
    np.testing.assert_allclose(unpack("start")[1:], op.start[0], atol=1e-11, rtol=0)
    assert len(rows) == 21
    for name in ("repair", "newton", "ordinary", "normalized"):
        y = op.start
        step = 2 if name == "repair" else 1
        for i in range(step, 7, step):
            y = (
                op.direction(y, repair=name == "repair")
                if name in ("repair", "ordinary")
                else op.newton(y, normalize=name == "normalized")
            )
            np.testing.assert_allclose(unpack(name + str(i))[1:], y.numpy()[0], atol=1e-10, rtol=0)


@pytest.mark.parametrize("q", [2, 3])
def test_angular_orders_and_coefficients(q):
    # The direct subtraction for q=3 loses over 110 decimal digits.
    with mp.workdps(200):
        m = 43
        t = mp.mpf(".0005")
        d = t * phi() ** -m
        result = [e for _, e in reference(m, d, 3, q == 3)]
        expected = list(direct(m, d, 3, q == 3))
        for r, (a, b, c) in enumerate(zip(result, expected, constants(q, 3), strict=True), 1):
            assert abs(a / b - 1) < mp.mpf("1e-42")
            assert abs(a / t ** (q**r) / c - 1) < mp.mpf("1e-5")
        for n in range(1, 8):
            errors = [e for _, e in reference(n, d, 5, q == 3)]
            assert all((v == 0) == (n <= 2 * k) for k, v in enumerate(errors, 1))
