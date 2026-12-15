from math import pi

import numpy as np
import pytest
from scipy.integrate import solve_ivp
import torch

from harness import TASKS, build_model
from harness.tasks import validate_bank
from harness.evaluation import score, check_training, check_model
from phase import BETA, K, LAWS, OMEGA, SLOPE, episodes, installed, simulate
from phase.models import Direct, RULES, integrate


def integrate_reference(x, law):
    z = np.zeros(2)
    out = []
    for u, h in x.astype(float):

        def rhs(_, z):
            q, v = z[0] - u, z[1]
            p = q * q + v * v
            if law == "duff":
                return [v, -K * q - BETA * q**3]
            rate = {
                "iso": pi / 3,
                "spin": OMEGA + SLOPE * p,
                "soft": 0.83 + 1.65 * p / (1 + 0.68 * p),
            }[law]
            return [-v * rate, q * rate]

        sol = solve_ivp(rhs, (0, h), z, method="DOP853", rtol=3e-13, atol=2e-14)
        assert sol.success
        z = sol.y[:, -1]
        out.append(z[0])
    return out


@pytest.mark.parametrize("law", LAWS)
def test_controlled_solution_and_common_data(law):
    with installed():
        task = TASKS["phase_" + law]
        data = task.batches(10, 8, 16, case_seed=15)
        validate_bank(task, data)
        alt = task.batches(17, 8, case_seed=15)
        for k, (x, y) in alt.items():
            assert torch.equal(x, data[k][0]) and torch.equal(y, data[k][1])
        p = {k: y.numpy().copy() for k, (_, y) in alt.items()}
        p["change"][:, -1] += 1.0
        stats = score(task, alt, p)
        assert stats.primary == pytest.approx(1) and stats.id_ok
        for name in ("change", "release"):
            x, y = data[name]
            u, v = data[name + "_steps"]
            assert torch.equal(u[:, :-256], x[:, :-1])
            assert torch.equal(x[:, -1:, 1:].expand(-1, 256, -1), u[:, -256:, 1:] * 256)
            torch.testing.assert_close(v[:, -1], y[:, -1], atol=2e-6, rtol=0)
        holds = data["change"][0][:2].double().numpy()
        holds[1, -1, 1] = 154.2
        y = np.array([integrate_reference(x, law) for x in holds])
        np.testing.assert_allclose(simulate(holds, law), y, atol=2e-9, rtol=0)
        assert not simulate(np.zeros_like(holds), law).any()


@pytest.mark.parametrize("rule", RULES)
def test_moving_center_and_proxy(rule):
    x = episodes(np.random.default_rng(17), 8)
    x[::2, 5, 0] = 0
    c, h = torch.from_numpy(x).double().split(1, -1)
    w = torch.full_like(c, OMEGA)
    g = torch.full_like(c, SLOPE)
    y = integrate(c, w, g, h, rule)
    ref = torch.from_numpy(simulate(x, "spin"))
    assert y.shape == (*x.shape[:2], 2)
    gaps = (y[..., 0] - ref).abs()
    assert (gaps[::2].max() < 1e-12).item() == (rule != "input")
    assert (gaps[1::2].max() < 1e-12).item() == (rule == "energy")
    fine = integrate(
        c.repeat_interleave(2, 1),
        w.repeat_interleave(2, 1),
        g.repeat_interleave(2, 1),
        h.repeat_interleave(2, 1) / 2,
        rule,
    )[:, 1::2]
    # The proxy's distance to its current center is constant throughout the hold.
    torch.testing.assert_close(y, fine, atol=2e-13, rtol=0)
    c, h = c[:2, :3].requires_grad_(), h[:2, :3].requires_grad_()
    assert torch.autograd.gradcheck(
        lambda c, h: integrate(c, w[:2, :3], g[:2, :3], h, rule), (c, h)
    )


@pytest.mark.parametrize("kind", ["token", "event", "direct", "bank", "square", "mlp", "saturate"])
def test_encoders_causality_and_gradients(kind):
    with installed():
        task = TASKS["phase_spin"]
        x = task.batches(42, 6)["id"][0]
        spec = (
            {"cell": "phase.models:Cell"} if kind == "token" else {"factory": "phase.models:Event"}
        )
        for rule in RULES:
            if kind in ("token", "event"):
                net = build_model(task, spec | {"kwargs": dict(rule=rule)}, 12)
            else:
                net = Direct(
                    task,
                    12,
                    rule=rule,
                    bank=kind in ("bank", "square", "mlp"),
                    head=kind if kind in ("mlp", "square") else "linear",
                    saturate=kind == "saturate",
                )
            net.train()
            check_training(net, task, x)
            net(x).square().mean().backward()
            assert all(
                p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()
            )
            check_model(net, task, x)
