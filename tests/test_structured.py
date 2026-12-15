import json
import pytest
import torch

from src.pilot import ROOT
from extension.structured import damped_step, polar_step, duffing, model, datasets
from extension.paths import controls, subdivide

torch.set_num_threads(1)
ARMS = json.loads((ROOT / "configs/structured.json").read_text())["arms"]


def test_polar_exact_and_derivative():
    torch.manual_seed(51)
    h = torch.randn(2, 4, dtype=torch.float64, requires_grad=True)
    c = torch.randn_like(h, requires_grad=True)
    r, w, b, g, t = [torch.rand(2, 2, dtype=h.dtype, requires_grad=True) for _ in range(5)]
    t = t[:, :1] * 0.65
    closed = polar_step(h, c, r, w, b, g, t)
    assert torch.autograd.gradcheck(polar_step, (h, c, r, w, b, g, t))
    assert torch.allclose(polar_step(h, c, r, w, b, g, t * 0), h)

    def f(x):
        a, d = x.chunk(2, -1)
        power = a.square() + d.square()
        decay = r + b * power
        speed = w + g * power
        return torch.cat((-decay * a - speed * d, -decay * d + speed * a), -1)

    e = h - c
    step = t / 360
    for _ in range(360):
        p = f(e)
        q = f(e + step * p / 2)
        u = f(e + step * q / 2)
        e = e + step / 6 * (p + 2 * q + 2 * u + f(e + step * u))
    torch.testing.assert_close(closed, c + e, atol=1e-8, rtol=0)


def test_damped_coordinates_and_switch():
    for w, r in ((1.1, 0.25), (0.0001, 0.5)):
        t = torch.tensor([[0.57]], dtype=torch.float64)
        state = t.new_tensor([[0.5, -0.3, 0.1]])
        a = t.new_tensor(
            [[0.0, 1.0, 0.0], [-(r * r + w * w), -2 * r, r * r + w * w], [0.0, 0.0, 0.0]]
        )
        expected = (torch.matrix_exp(t.item() * a) @ state[0])[:2]
        out = damped_step(state[:, :2], state[:, 2:], t.new_tensor(r), t.new_tensor(w), t)
        torch.testing.assert_close(out[0], expected, atol=1e-12, rtol=0)


def test_duffing_convergence_and_pairing():
    x = controls(32, 24, 1, 234)
    torch.testing.assert_close(duffing(x), duffing(x, 32), rtol=0, atol=3e-6)
    a = datasets("duffing", 911, 24, 16)
    b = datasets("hold_duffing", 911, 24, 16)
    for split in a:
        if split != "train":
            torch.testing.assert_close(a[split], b[split], rtol=0, atol=0)
    torch.testing.assert_close(a["train"][0][1::2], b["train"][0][1::2])
    assert torch.equal(a["train"][0][..., 2], b["train"][0][..., 2])
    assert torch.equal(b["train"][0][::2, ::3, :2], b["train"][0][::2, 2::3, :2])
    assert torch.equal(a["zero"][1][:, -1], a["zero"][1][:, -2])


@pytest.mark.parametrize("arm", ARMS)
def test_models_causal_and_no_feedthrough(arm):
    torch.manual_seed(7)
    net = model(arm, {"width": 16}).double()
    x = controls(3, 9, 1, 12)
    x[:, -1, 2] = 0.0
    pred = net(x)
    torch.testing.assert_close(pred[:1, :3], net(x[:1, :3]))
    view, kind = arm.split("_")
    if view in ("norm", "linear", "local"):
        torch.testing.assert_close(pred[:, -1], pred[:, -2], rtol=0, atol=2e-12)
        if kind != "liquid":
            torch.testing.assert_close(net(subdivide(x, 5))[:, 4::5], pred, rtol=0, atol=2e-12)
    pred.square().mean().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())
