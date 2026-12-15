import csv
from fractions import Fraction
from unittest.mock import patch

import pytest
import torch

import offgrid
from fractional import model
from offgrid.tableau import apply
from scripts.half_cycle import experiment
from scripts.multiples import DEST, RULES, TIMES, advance, contrasts, controls, scheme, targets


def test_clock_rule_cost_and_order():
    x = torch.tensor([[0.25]], dtype=torch.double)

    def d(z):
        return z * z / 8 - z / 2

    for k in range(1, 5):
        u = Fraction(k) + Fraction(1, 2)
        t = torch.full_like(x, float(u))
        counts = (1, k + 1, k + 2, k + 3, 2 * k + 2, 2 * k + 2)
        for rule, cost in zip(RULES, counts, strict=True):
            result, n = advance(d, x, t, rule)
            assert n == cost
            if rule == "staged":
                target = apply(d, Fraction(1, 4), u, k + 1)
                assert abs(result.item() - float(target)) < 1e-14
            if k == 1 and rule in ("newton", "staged"):
                target, _ = offgrid.advance(d, x, t, rule + "4")
                torch.testing.assert_close(result, target, atol=1e-14, rtol=1e-14)

            def affine(y):
                return -1.8 * y + 0.05

            a, _ = advance(affine, x, t, "newton")
            b, _ = advance(affine, x, t, "staged")
            torch.testing.assert_close(a, b, atol=1e-13, rtol=1e-13)
    with pytest.raises(ValueError):
        scheme(5, "staged")
    with pytest.raises(ValueError):
        advance(d, x, torch.tensor([[1.0], [1.5]]), "unit")


def test_networks_and_controls():
    x = controls([781], 5)
    assert x.shape == (1, 5, 5, 24, 3)
    assert (x[:, :, :, :, :2] == x[:, :1, :, :, :2]).all()
    _, error, _ = targets("oscillator", x)
    assert error.max() < 1e-10
    for kind in ("gru", "liquid", "affine"):
        net = model(None, 12, kind=kind).eval()
        y = net(x[0, 0])
        net.cell = offgrid.Intervals(net.cell, "staged")
        with patch.object(offgrid, "advance", advance):
            assert torch.equal(y, net(x[0, 0]))
            net.cell.calls = 0
            assert torch.isfinite(net(x[0, -1])).all()
            assert net.cell.calls == 2 * len(TIMES) * 5 * 24


def test_multiples_missing_trial():
    if (DEST / "scores.csv").exists():
        with (DEST / "scores.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        tests, pairs = contrasts(rows)
        assert len(tests) == 24 and len(pairs) == 288
        rows.pop()
    else:
        rows = []
    with pytest.raises(ValueError, match="inventory"):
        contrasts(rows)


def test_half_cycle():
    rows, _ = experiment(8, (24,))
    last = {r["rule"]: r["amplification"] for r in rows if r["step"] == 16}
    assert last["newton"] > 6 and last["staged"] <= 1
