from fractions import Fraction as Q

import numpy as np
import pytest
import torch

from harness.tasks import validate_bank
from lifting import Learned, N, STEP, TASK, XS, YS, generate, installed, spline
from scripts.root_floor import KNOTS, VALUES, certificate, full, grid, root
from scripts.lift_scores import calibration, check_map, decision_table, lookup, paired_scores, paths


def test_rational_bound():
    table, proof = certificate()
    assert len(table) == 9 and Q(proof["unit_error"]) == Q(1, 192)
    assert Q(grid(4096)["lower"]) == Q(163, 32768)
    assert all((x * N / 16).denominator == 1 for x in KNOTS)
    assert max(abs(full(x) - root(root(x))) for x in KNOTS) == Q(1, 12)


def test_indistinguishable():
    with installed():
        bank = TASK.batches(1, 24, 32, case_seed=44)
        validate_bank(TASK, bank)
        other = TASK.batches(2, 24, 32, case_seed=44)
    assert not torch.equal(bank["train"][0], other["train"][0])
    for key in ("hold", "switch", "long"):
        x, a = bank[key + "_a"]
        y, b = bank[key + "_b"]
        assert torch.equal(x, y) and not torch.equal(a, b)
        assert torch.equal(a, other[key + "_a"][1])
        assert torch.equal(b[:, 1:], a[:, :-1])
        if key == "hold":
            assert torch.equal(a[:, 1::2], b[:, 1::2])
    with pytest.raises(ValueError):
        generate(4, 3, 11, half=True, hold=True)


def test_two_worlds_and_exact_spline():
    x, a, b = generate(48, 50, 1, half=True)
    net = Learned("lift").double()
    slopes = np.diff(np.interp(np.linspace(0, 1, N + 1), XS, YS)) * N
    net.weights.data.copy_(torch.from_numpy(slopes))
    torch.testing.assert_close(
        net.coordinates(x.double()), torch.cat((a, b), 2).double(), rtol=0, atol=5e-8
    )
    one = torch.tensor([[[1.0, 0.0, STEP / 2]]], dtype=torch.float64)
    value = net.coordinates(one).flatten()
    torch.testing.assert_close(value, torch.tensor([61 / 192, 1.0], dtype=torch.float64))
    never = torch.zeros(11, dtype=torch.bool)
    pts = torch.linspace(0, 1, 11, dtype=torch.float64)
    torch.testing.assert_close(
        spline(net.weights, ~never, pts), 1 - spline(net.weights, never, 1 - pts)
    )


@pytest.mark.parametrize("kind", ("stable", "loose", "lift"))
def test_exact_composition(kind):
    net = Learned(kind)
    x, _, _ = generate(5, 32, 11, half=True, hold=True)
    y = x[:, ::2].clone()
    y[..., 2] = STEP
    out = net.coordinates(x)
    torch.testing.assert_close(net.coordinates(y), out[:, 1::2], rtol=0, atol=0)
    out.square().mean().backward()
    assert torch.isfinite(net.weights.grad).all()


def test_all_segments_and_two_worlds():
    slopes = (
        np.diff(np.interp(np.linspace(0, 1, N + 1), XS, np.array(VALUES, dtype=float) / 16)) * N
    )
    result, probes = check_map(np.clip(slopes, 0, 1), True)
    assert result["uniform"] == pytest.approx(1 / 192)
    assert result["probes"] == pytest.approx(1 / 192)
    assert len(probes["adaptive"]) == 8
    assert check_map(np.full(N, 1.67), False)[0]["uniform"] > 0.5
    r, selected = calibration()
    assert r.shape == (3, 2) and (selected == [0, 1]).all()
    x, u, v = generate(50, 12, 311, half=True)
    a, b = [z[..., 0].double().numpy() for z in (u, v)]
    np.testing.assert_allclose(paths(x, XS, YS), np.stack((a, b), -1), atol=4e-8)
    row = paired_scores((a + b) / 2, (a + b) / 2, a, b, False)
    assert row["floor"] == pytest.approx(row["joint"])
    assert paired_scores(a, b, a, b, True)["joint"] == 0
    x, u, _ = generate(200, 4, 100)
    xp, yp = lookup(x, u)
    np.testing.assert_allclose(yp, np.interp(xp, XS, YS), atol=4e-8)


def test_ruling():
    rows = [
        dict(seed=seed, method=m, joint=joint, qualified=True, part=part)
        for seed in range(12)
        for m, joint in zip(
            ("stable", "loose", "gru", "liquid", "swiglu", "mean", "probe"),
            (1.0, 1.0, 1.0, 1.0, 0.49, 0.5, 0.1),
            strict=True,
        )
        for part in ("hold_odd", "switch", "long")
    ]
    tests, pairs = decision_table(rows, range(12))
    assert len(pairs) == 72 and sum(t["passes"] for t in tests) == 5
