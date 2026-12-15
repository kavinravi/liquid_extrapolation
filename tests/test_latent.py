import math

import pytest
import torch

from aliasing import BASE, controls
from deformations import law
from harness import get_task
from harness.plan import digest
from harness.tasks import validate_bank
from latent import Switched, WORLDS, installed, predict, simulate, summarize


def test_hidden_laws_and_task_contract():
    seed = 7321
    with installed():
        for name in WORLDS:
            t = get_task(name)
            bank = t.batches(seed, 12, 128)
            validate_bank(t, bank)
            arrays = {k: y.numpy() for k, (_, y) in bank.items() if k != "train"}
            assert digest(summarize(arrays, arrays))
            assert not t.observed and bank["id"][0].shape == (12, 24, 3)
            for rank in (1, 2, 4):
                model = Switched(t, 16, rank=rank)
                model(bank["train"][0]).square().mean().backward()
                assert torch.isfinite(model.raw.grad).all() and model.raw.grad.abs().sum() > 0
                assert torch.isfinite(model(bank["mixed"][0])).all()
        a = get_task("latent_low").batches(seed, 12)
        b = get_task("latent_high").batches(seed, 12)
    for k in a:
        assert torch.equal(a[k][0], b[k][0])
        assert torch.equal(a[k][1], b[k][1]) == (k in ("inside", "double"))


def test_hidden_noncommuting_analytic_reference():
    seed = 7313
    u, m, d = controls(19, 484)
    p = law(seed)
    w = torch.eye(3, dtype=torch.double).repeat(2, 2, 1, 1)
    for mode in (0, 1):
        shear = (2 * mode - 1) * (0.03 + 0.16 * p["shear"][mode])
        s = torch.tensor([[1.0, 0], [shear, 1]], dtype=torch.double)
        a, b = p["rate"][mode], p["omega"][mode] + math.tau
        g = s @ torch.tensor([[-a, -b], [b, -a]], dtype=torch.double) @ torch.linalg.inv(s)
        for i, dt in enumerate((31 / 32, 33 / 32)):
            f = torch.matrix_exp(g * dt)
            w[i, mode, :2, :2] = f
            w[i, mode, :2, -1] = (torch.eye(2) - f)[:, 0] * p["gain"][mode]
    f, g = w[0, :, :2, :2]
    assert not torch.allclose(f @ g, g @ f)
    for time in (d, 1.125, 1.5, 4.5):
        x, y = simulate(u, m, 0 * d + time, seed, 1)
        torch.testing.assert_close(predict(w, x), y.double(), atol=6e-7, rtol=0)
    x[0, 0, 2] = BASE / 64
    with pytest.raises(ValueError):
        predict(w, x)
