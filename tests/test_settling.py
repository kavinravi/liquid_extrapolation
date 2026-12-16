"""Stationary limit, constrained calibration, training identity and mixture tests."""

from itertools import product

import pytest
import torch

from contexts import KINDS, META, episodes
from dwell import Interval
from harness import TASKS, evaluation
from harness.tasks import validate_bank
from settling import Settling, calibrated, installed, stationary
from retrofits import installed as earlier

CELLS = ("swiglu", "affine", "warp", "frozen", "end", "lag")


@pytest.mark.parametrize("cell", CELLS)
def test_stationary_limit_and_split(cell):
    torch.manual_seed(8529)
    with installed(), torch.no_grad():
        t = TASKS["settle_lag"]
        model = Settling(t, 24, cell=cell, anchor=True, unit=True).double()
        bank = t.batches(143, 6)
        sample = bank["longer"][0].double()
        cmd = sample[..., META:]
        long = sample.clone()
        long[..., -1] = 1e7
        probe = long[..., META:]
        result = Interval.features(model, probe)
        torch.testing.assert_close(
            stationary(model, cmd), result, atol=1e-12, rtol=1e-12
        )
        torch.testing.assert_close(model(long), probe[..., :1], atol=1e-11, rtol=1e-11)
        after = sample.clone()
        after[:, -1, -1] = 1e7
        torch.testing.assert_close(
            model(after)[:, -1], probe[:, -1, :1], atol=1e-11, rtol=1e-11
        )
        if cell not in ("frozen", "end"):
            for g, n in (("uneven", 2), ("repeat_four", 4), ("repeat_eight", 8)):
                key = {2: "longer", 4: "four", 8: "eight"}[n]
                torch.testing.assert_close(
                    model(bank[g][0].double())[:, n - 1 :: n],
                    model(bank[key][0].double()),
                    rtol=1e-6,
                    atol=1e-7,
                )


@pytest.mark.parametrize("noise,unit", product((0.001, 0.005**2), (True, False)))
def test_calibration_against_primal(noise, unit):
    torch.manual_seed(913)
    p = torch.randn(3, 12, 16, dtype=torch.double)
    p[:, :, 2] = p[:, :, 1]
    q = torch.randn(3, 20, 16, dtype=torch.double)
    y = torch.randn(3, 12, 1, dtype=torch.double)
    actual = calibrated(p, q, y, unit, noise)
    for c, h, v, r in zip(p, q, y, actual, strict=True):
        a = c.T @ c + 16 * noise * torch.eye(16, dtype=c.dtype)
        rhs = c.T @ v
        if unit:
            a = torch.nn.functional.pad(a, (0, 1, 0, 1), value=1)
            a[-1, -1] = 0
            rhs = torch.nn.functional.pad(rhs, (0, 0, 0, 1), value=1)
        w = torch.linalg.solve(a, rhs)[:16]
        torch.testing.assert_close(h @ w, r, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("kind", KINDS)
def test_bank_matches_retained_pilot(kind):
    with earlier():
        pilot = TASKS["blend_" + kind].batches(5, 6, case_seed=149501)
    with installed():
        t = TASKS["settle_" + kind]
        bank = t.batches(5, 6, 12, case_seed=149501)
        validate_bank(t, bank)
        for k in pilot:
            torch.testing.assert_close(bank[k], pilot[k], atol=0, rtol=0)
        torch.testing.assert_close(
            bank["train"], episodes(kind, 5, 12, True), rtol=0, atol=0
        )
        for name in ("longer_blank", "eight_blank"):
            assert torch.count_nonzero(bank[name][0][:, 0, 2:META:4]) == 0
        data = bank["eight_difference"]
        assert torch.equal(data[1], (bank["eight"][1] - bank["eight_second"][1]) / 2)


@pytest.mark.parametrize(
    "cell,anchor,unit", product(CELLS, (True, False), (True, False))
)
def test_causal_update_and_readout(cell, anchor, unit):
    torch.manual_seed(942)
    with installed():
        task = TASKS["settle_exchange"]
        model = Settling(task, 16, cell=cell, anchor=anchor, unit=unit, noise=0.005**2)
        bank = task.batches(91, 6, 8)
        x, y = bank["train"]
        evaluation.check_model(model, task, bank["eight"][0])
        evaluation.check_training(model, task, x)
        loss = (model(x) - y).square().mean()
        loss.backward()
        assert all(
            p.grad is not None and p.grad.isfinite().all() for p in model.parameters()
        )
        result = evaluation.evaluate(model, task, bank=bank)
        for k in ("difference", "gain", "eight_difference", "eight_gain"):
            assert result.metrics[k]["max_residual"] < 1e-4
        blank = result.metrics["eight_blank"]["rms"]
        assert (blank > 1e-6) == unit
