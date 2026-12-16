from itertools import product

import numpy as np
import pytest
import torch

import encoders as e
import motifs
from encoders.models import MODELS, model
from harness.tasks import get_task, validate_bank
from scripts import motifs_curvature as gn
from scripts.motifs_checks import PAIRS


def test_input_dictionary():
    z, w = np.polynomial.legendre.leggauss(3)
    x = np.array(list(product(z, repeat=4)))
    p = np.array(list(product(w / 2, repeat=4))).prod(axis=1)
    h = e.dictionary(x)
    np.testing.assert_allclose(p @ h, 0, atol=1e-15)
    np.testing.assert_allclose((p * h.T) @ h, np.eye(14), atol=2e-15)
    np.testing.assert_array_equal(e.dictionary(torch.from_numpy(x)).numpy(), h)
    u = e.projection(14)
    np.testing.assert_allclose(u.T @ u, np.eye(4), atol=1e-14)


def test_orders_and_new_starts():
    with e.installed():
        for d in motifs.ORDERS:
            for panel, (a, b) in PAIRS.items():
                tasks = [get_task(f"encoders_{f}_{d}") for f in (a, b)]
                left, right = [t.batches(1, 17, 51) for t in tasks]
                validate_bank(tasks[0], left)
                blind = d == "two" or d == "three" and panel == "damping"
                for split in ("train", "id", "outer", "held", "probe", "joint"):
                    assert torch.equal(left[split][0], right[split][0])
                    same = torch.equal(left[split][1], right[split][1])
                    assert same == (split == "held" or blind and split not in ("probe", "joint"))
                for a0, b0 in (("outer", "id"), ("joint", "probe")):
                    first = left[b0][0]
                    second = left[a0][0]
                    assert torch.equal(first[..., 4:], second[..., 4:])
                    assert torch.max(first[:, 0, :4].abs()) <= 1
                    assert torch.min(second[:, 0, :4].abs()) >= 1.1
                    assert torch.max(second[:, 0, :4].abs()) <= 1.5
                    assert torch.count_nonzero(second[:, 1:, :4]) == 0


@pytest.mark.parametrize("law", motifs.SYSTEMS)
def test_true_unknown_coordinates(law):
    with e.installed():
        task = get_task(f"encoders_{law}_four")
        bank = task.batches(17, 25, 256)
        rates, g = motifs.physical(motifs.system(17, law))
        for kind in ("free", "orthogonal"):
            net = model(task, 32, kind).double()
            net.net = gn.inject(gn.pack(g, rates, "full"), "full")
            with torch.no_grad():
                net.weight.copy_(torch.from_numpy(e.projection(17)))
                for x, y in bank.values():
                    torch.testing.assert_close(net(x.double()), y.double(), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("name", MODELS)
def test_encoders_forward_and_gradient(name):
    torch.manual_seed(421)
    with e.installed():
        task = get_task("encoders_lossy_three")
        x, y = task.batches(12, 8)["joint"]
        net = model(task, 32, name)
        p = net(x)
        assert torch.count_nonzero(p[:, :-1]) == 0 and p.shape == y.shape
        (p - y).square().mean().backward()
        assert all(m.grad is not None and torch.isfinite(m.grad).all() for m in net.parameters())
        if name == "orthogonal" or name.startswith("orth_"):
            u = net.weight
            torch.testing.assert_close(u.T @ u, torch.eye(4))
            torch.testing.assert_close(net.start(x[:, :1, :4]), e.dictionary(x[:, :1, :4]) @ u)


def test_joint_comparisons():
    from scripts import encoders_summary as s

    rows = {}
    for p, d, m, seed in product(s.main.PANELS, s.main.ORDERS, MODELS, s.SEEDS):
        size = {"two": 1.0, "three": 0.4, "four": 0.05}[d]
        rows[p, d, m, seed] = dict(
            first=True,
            id_ok=not (m == "linear" and seed == s.SEEDS[-1]),
            id=0.1,
            probe=size,
            swap=size,
            chain=size,
            joint=size * 2,
            outer=2 - size,
            difference=size,
            zero_probe=1.0,
            zero_swap=1.0,
            zero_chain=1.0,
            zero_joint=2.0,
            zero_outer=3 + size,
            floor=0.9,
        )
    tests, draws, extra, changes = s.compute(rows)
    assert (
        len(tests) + len(extra) == 3496 and len(changes) == 136 * 32 and len(draws) == 168 * 3 * 32
    )
    for r in tests:
        if "linear" in (r["model"], r["control"]) or r["policy"] == r["reference"]:
            assert r["direction"] == 0 and r["p_holm"] == 1
        else:
            assert r["direction"] == (-1 if r["metric"] == "outer" else 1)
    mismatch = rows["dense", "four", "swiglu", s.SEEDS[0]]
    mismatch["zero_joint"] += 1
    with pytest.raises(ValueError, match="Unpaired eval"):
        s.compute(rows)
