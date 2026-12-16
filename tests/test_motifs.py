from collections import Counter
from itertools import pairwise

import numpy as np
import pytest
import torch
from scipy.linalg import expm

import motifs as m
from harness.tasks import get_task, validate_bank
from motifs.models import MODELS, PHYSICAL, model
from scripts.motifs_checks import pair_error


def test_pair_floor():
    y, z = np.arange(3.0), np.array([-1.0, 0.5, 1.0])
    p = (y + z) / 2
    assert pair_error(y, z, p, p, True)["excess"] == 0
    d = pair_error(y, z, p + 2, p + 2, True)
    assert d["excess"] == pytest.approx(4)
    solved = pair_error(y, z, y, z, False)
    assert solved["rms"] == 0 and solved["excess"] < 0


def test_matched_times_and_counts():
    for word in m.SWAPS:
        assert word[0] == "A" and word[-1] == "C" and word not in m.ORDERS.values()
        assert Counter(pairwise(word)) == Counter(pairwise(m.ORDERS["four"]))
    for split in ("train", "id"):

        def table(x):
            return np.stack([x[..., -1][x[..., j] == 1].reshape(len(x), 3) for j in range(4, 7)])

        x = [m.generate(73, w, "CAB", split, 128) for w in m.ORDERS.values()]
        if split == "id":
            x.append(m.generate(73, "", "CAB", "swap", 128))
        for other in x[1:]:
            np.testing.assert_array_equal(table(x[0]), table(other))
            np.testing.assert_array_equal(x[0][:, 0, :4], other[:, 0, :4])
    assert not np.any(x[0][:, 1:, :4])
    np.testing.assert_allclose(np.linalg.norm(x[0][:, 0, :4], axis=1), 2, atol=2e-7)


@pytest.mark.parametrize("name", m.SYSTEMS)
def test_dense_oracle(name):
    law = m.system(983, name)
    generators, sensor = m.physical(law)
    assert np.linalg.norm(sensor) == pytest.approx(1)
    assert np.linalg.eigvalsh(generators + generators.swapaxes(-1, -2)).max() < 1e-14
    assert np.linalg.norm(generators, ord=2, axis=(1, 2)).max() < 1.01
    for key in m.SPLITS:
        x = m.generate(983, m.ORDERS["three"], law[-1], key, 2)
        z = x[:, 0, :4].astype(float)
        for tokens in x.transpose(1, 0, 2):
            for i, a in enumerate(tokens[:, 4:7].argmax(-1)):
                z[i] = z[i] @ expm(tokens[i, -1] * generators[a])
        np.testing.assert_allclose(m.observe(x, law), z @ sensor, atol=2e-13)


@pytest.mark.parametrize(
    "a,b,blind", [("plus", "minus", ("two",)), ("lossless", "lossy", ("two", "three"))]
)
def test_hidden_pairs(a, b, blind):
    with m.installed():
        for design in m.ORDERS:
            first, second = [get_task(f"motifs_{k}_{design}").batches(37, 48, 128) for k in (a, b)]
            for split in m.SPLITS:
                x, y = first[split]
                assert torch.equal(x, second[split][0])
                assert not x[:, :-1, 7].any() and torch.all(x[:, -1, 7] == 1)
                assert not y[:, :-1].any()
                hidden = split in ("reverse", "held") or (
                    design in blind and split in ("train", "id")
                )
                assert torch.equal(y, second[split][1]) == hidden
            assert torch.equal(first["mixed"][1][:, -1], first["fine"][1][:, -1])
            assert torch.equal(first["mixed"][0][..., -1], 2 * first["fine"][0][:, ::2, -1])
            for k in ("early", "long"):
                assert torch.equal(first[k][0][..., :-1], first["probe"][0][..., :-1])


def test_every_head_and_progressive_reading():
    with m.installed():
        task = get_task("motifs_minus_four")
        batch = task.batches(405, 8, 8)
        validate_bank(task, batch)
        x, y = batch["train"]
        for kind in MODELS:
            torch.manual_seed(105)
            net = model(task, 16, kind)
            p = net(x)
            assert p.shape == y.shape and not p[:, :-1].any()
            (p - y).square().mean().backward()
            assert all(
                w.grad is not None and torch.isfinite(w.grad).all() for w in net.parameters()
            )
            xread = x.clone()
            xread[..., 7] = 1
            all_steps = net(xread)
            torch.testing.assert_close(all_steps[:, :4], net(xread[:, :4]), atol=2e-6, rtol=1e-6)
            if kind in PHYSICAL:
                net.double()
                rates = net.rates().detach()
                assert torch.linalg.eigvalsh(rates + rates.mT).max() < 1e-13
                if kind not in ("midpoint", "fixed"):
                    a, b = [net(batch[k][0].double())[:, -1] for k in ("mixed", "fine")]
                    torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-12)


def test_motif_decisions():
    from itertools import product
    from scripts import motifs_summary as s

    data = {}
    for p, d, method, seed in product(s.PANELS, s.ORDERS, MODELS, s.SEEDS):
        value = {"two": 1.0, "three": 0.1, "four": 0.8}[d]
        data[p, d, method, seed] = dict(
            first=True,
            id_ok=not (p == "sign" and method == "skew" and seed == s.SEEDS[0]),
            id=0.01,
            probe=value,
            swap=value,
            chain=value,
            difference=value,
            zero_probe=1.0,
            zero_swap=1.0,
            zero_chain=1.0,
        )
    tests, draws = s.compute(data)
    assert len(tests) == 1554 and len(draws) == 111 * 3 * 32
    for r in tests:
        if r["qualified"] < 32 or r["policy"] == r["reference"]:
            assert not r["direction"] and r["p_holm"] == 1
        else:
            assert r["direction"] == (-1 if r["reference"] == "three" else 1)
            if r["metric"] == "margin":
                assert r["both"]
