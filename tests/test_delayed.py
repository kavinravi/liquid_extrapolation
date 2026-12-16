import math

import numpy as np
import pytest
import torch
from scipy.integrate import quad

from commission import installed
from delayed import Delayed, delay_bias
from dwell import Interval
from harness import TASKS, evaluation


@pytest.mark.parametrize("order", [2, 3, "mix"])
def test_weights_match_quadrature_and_gradients(order):
    x = torch.tensor([0.0, 0.00001, 1.6, 3.0, 0.06], dtype=torch.double)
    tri = x.new_ones(len(x), len(x)).triu()
    logits = x.new_tensor([0.1, 0.6, 0.3]).log()
    mix = logits.exp().numpy() if order == "mix" else np.eye(3)[order - 1]

    def masses(held, logmix):
        e = torch.cat([held.new_zeros(1), held])
        return delay_bias(e, tri, order, logmix).exp()

    got = masses(x[1:], logits)
    torch.testing.assert_close(got.sum(-1), x.new_ones(len(x)), atol=1e-13, rtol=1e-13)
    assert torch.count_nonzero(got.triu(1)) == 0
    for i in range(len(x)):
        for j in range(i + 1):
            a = float(x[j + 1 : i + 1].sum())
            b = float(x[j]) + a if j else np.inf
            p = quad(
                lambda t: math.exp(-t) * (mix[0] + t * mix[1] + 0.5 * t * t * mix[2]),
                a,
                b,
            )[0]
            assert float(got[i, j]) == pytest.approx(p, abs=1e-27, rel=1e-9)
    assert torch.autograd.gradcheck(
        masses, (x[1:].requires_grad_(), logits.requires_grad_())
    )


@pytest.mark.parametrize("lag", [True, False])
@pytest.mark.parametrize("local", [True, False])
def test_first_order_limit_matches_frozen_network(lag, local):
    with installed():
        task = TASKS["commission_dev"]
        torch.manual_seed(102)
        b = Delayed(task, 16, order="mix", local=local, lag=lag).double()
        torch.manual_seed(102)
        a = Interval(
            task,
            16,
            cell="lag" if lag else "swiglu",
            both=lag,
            rates="command",
            local=local,
        ).double()
        with torch.no_grad():
            b.logits[..., 1:] = -1000
        x = task.batches(8021, 4)["id"][0].double()
        pa, pb = a(x), b(x)
        torch.testing.assert_close(pa, pb, atol=2e-12, rtol=1e-11)
        pa.square().sum().backward()
        pb.square().sum().backward()
        for name, p in a.named_parameters():
            torch.testing.assert_close(
                p.grad, b.get_parameter(name).grad, atol=1e-9, rtol=1e-8
            )


@pytest.mark.parametrize("order", [2, 3, "mix"])
@pytest.mark.parametrize("lag", [True, False])
def test_full_prompts_training_and_split_endpoints(order, lag):
    with installed():
        task = TASKS["commission_test"]
        data = task.batches(8022, 4, 16)
        torch.manual_seed(2959)
        net = Delayed(task, 16, order=order, local=True, lag=lag)
        with torch.no_grad():
            net.modulate.weight.normal_()
        x, y = data["train"]
        evaluation.check_training(net, task, x)
        evaluation.check_model(net, task, data["longer"][0])
        (net(x) - y).square().mean().backward()
        assert all(
            p.grad is not None and p.grad.isfinite().all() for p in net.parameters()
        )
        if order == "mix":
            assert net.logits.grad.abs().min() > 0
        net.double()
        full = net(data["longer"][0].double())
        for grid in ["equal", "uneven"]:
            split = net(data[grid][0].double())[:, 1::2]
            torch.testing.assert_close(full, split, atol=2e-12, rtol=1e-11)


def test_extremes():
    exposure = torch.tensor([[0.0, 1e-6, 0.1, 1000.0, 10000.0]], requires_grad=True)
    tri = torch.ones(5, 5).triu()
    bias = delay_bias(exposure, tri, 3)
    assert bias[0].tril().isfinite().all()
    assert bias[0, 1, 1].exp().item() == pytest.approx(1e-18 / 6, abs=1e-24)
    bias[0].tril().sum().backward()
    assert exposure.grad.isfinite().all()
    with pytest.raises(ValueError):
        delay_bias(exposure, tri, 4)


def test_fixed_additions_matching_and_decision_family():
    from harness.plan import load_config
    from scripts.erlang_contrasts import REPEATS, base, configuration, hypotheses, merge
    from src.pilot import ROOT

    with installed():
        for g in ("a", "b"):
            parent = load_config(ROOT / f"configs/commission_{g}.json")
            plan = load_config(ROOT / f"configs/erlang_{g}.json")
            assert configuration(parent) == plan
            assert tuple(m for m in plan["models"] if m in parent["models"]) == REPEATS
    old = tuple(parent["models"]) + base.CONTROLS
    new = tuple(m for m in plan["models"] if m not in REPEATS)
    cases = list(hypotheses(old, new))
    assert len(cases) == len(set(cases)) == 60508
    assert not set(cases).intersection(base.hypotheses(old))
    common = dict.fromkeys(base.FIELDS.values(), 0.0)
    a = {
        (base.TASK, m, 31): dict(model=m, seed=31, params=48, passed=0, **common)
        for m in REPEATS
    }
    b = {k: r | {"ms": 0.2} for k, r in a.items()}
    assert merge(a, b, [31]) == a
    b[base.TASK, REPEATS[0], 31]["id_rmse"] = 0.01
    with pytest.raises(ValueError, match="repeated control"):
        merge(a, b, [31])
