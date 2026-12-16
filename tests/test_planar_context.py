from itertools import product

import pytest
import torch

import planar
import readouts
from harness import TASKS
from planar.models import Field
from scripts.planar_context import collapse, drift, held, predict
from scripts.planar_recovery_summary import ALL, METHODS, pairs


@torch.inference_mode()
def test_interventions_are_exact_for_a_commandwise_bias():
    torch.manual_seed(441)
    with planar.installed():
        model = Field(TASKS["planar_cells_unit"], 32, "liquid").double().eval()
    model.coef.normal_(std=0.1)
    model.sensor.normal_()
    x = torch.from_numpy(readouts.generate(2, "mixed", 16)).double()
    u = x.clone()
    u[..., 2] = 0
    with pytest.raises(ValueError, match="Missing command"):
        drift(model, u)
    shift = torch.tensor([[0.15, 0.2], [0.34, -0.14]], dtype=torch.double)
    model.controller.path = lambda x: shift[x[..., 2].long()]
    mean, _ = drift(model, x)
    torch.testing.assert_close(mean, 0.1 * shift.tanh())
    y = model.path(x)[:, -1, 0]
    out, *_ = predict(model, collapse(model, mean), x)
    for col in out.T[:3]:
        torch.testing.assert_close(col, y, atol=1e-12, rtol=0)
    assert (out[:, 3] - y).abs().max() > 0.05


def test_held_changes_only_past_commands():
    class Summation:
        def path(self, x):
            return x[..., 2:3].cumsum(1) + x[..., 4:]

    x = torch.from_numpy(readouts.generate(3, "switch", 24))
    actual = held(Summation(), x)
    expected = x[..., 2:3] * torch.arange(1, 5)[None, :, None] + x[..., 4:]
    assert torch.equal(actual, expected)
    assert not torch.equal(actual, Summation().path(x))


def test_recovery_pairs_cannot_compare_on_different_measurements():
    roster = tuple(pairs())
    noisy = {"noisy_" + m for m in METHODS}
    assert len(set(map(frozenset, roster))) == len(roster) == 40
    assert {v for pair in roster for v in pair} <= set(ALL)
    assert all((m in noisy) == (c in noisy) for m, c in roster)
    assert set(
        product(
            ("clean_" + m for m in ("copy_refined", "wide")),
            ("liquid", "gru", "context_gru", "context_liquid"),
        )
    ) <= set(roster)


def test_paired_history_unchanged_and_margin_is_absolute():
    from scripts.planar_context_summary import PANELS, SEEDS, VARIANTS, compute

    def case(m):
        held = m.endswith("_held")
        return dict(
            first=True,
            id_ok=True,
            switch=0.5 if m.endswith("_full") else 0.56,
            id=0.12 if held or m.endswith("_full") else 0.178,
            long=0.5,
            chain=0.7 if m.endswith("_off") else 0.8,
            consistency=0.1,
        )

    grid = {k: case(k[1]) for k in product(PANELS, VARIANTS, SEEDS)}
    tests, draws = compute(grid)
    assert len(tests) == 660 and len(draws) == 4224
    assert all(t["both"] for t in tests if t["metric"] == "margin")
    assert all(
        t["direction"] == -1 for t in tests if t["metric"] == "chain" and t["control"] == "off"
    )
    assert all(t["ties"] == 32 for t in tests if t["metric"] == "long")
    assert min(t["p_holm"] for t in tests) == pytest.approx(660 * 2**-31)
