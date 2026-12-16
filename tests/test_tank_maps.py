import json
from pathlib import Path

import numpy as np
import pytest
import torch

from basisfit import Basis
from contexts import COUNT, META, installed
from differentials.models import Trace
from dwell import Interval
from harness import TASKS
from scripts import tank_maps as t


def drive():
    return np.random.default_rng(802).uniform(-1, 1, 16).repeat(5)


def test_fixed_commands_and_never_revealing_later_actions():
    u = drive()
    base = t.commands(u, "hold")
    assert (base[..., 1] == 0).all()
    for g in t.GRIDS:
        x = t.commands(u, g)
        assert np.array_equal(base[:, :COUNT, 0], x[:, :COUNT, 0])
        np.testing.assert_allclose(
            x[:, COUNT:, 2].sum(1), {"half": 0.5, "quarter": 0.25}.get(g, 1) * 3.75
        )
    part = t.commands(u, "split")
    assert np.array_equal(part[:, COUNT:, 0], base[:, COUNT:, 0].repeat(5, 1))
    assert np.array_equal(
        t.commands(u, "unchanged")[:, COUNT:, 0],
        base[:, COUNT - 1 : COUNT, 0].repeat(3, 1),
    )
    different = u.copy()
    different[20:25] += 1
    changed = t.commands(different, "hold")
    assert np.array_equal(base[0, : COUNT + 1], changed[0, : COUNT + 1])
    assert not np.array_equal(base[0], changed[0])


@pytest.mark.parametrize("spec", ["swiglu", "gru", "liquid", "clock"])
@torch.inference_mode()
def test_extracted_maps_equal_independent_forward_predictions(spec):
    torch.manual_seed(4800)
    u = drive()
    with installed():
        task = TASKS["context_direct"]
        model = (
            (
                Interval(task, 12, cell="warp", rates="command")
                if spec == "clock"
                else Basis(task, 12, spec=spec)
            )
            .eval()
            .double()
        )
        matrix = t.maps(model, u)
        history = torch.randn(len(t.START), COUNT, 1, dtype=torch.double)
        for i, k in enumerate(t.GRIDS):
            commands = torch.from_numpy(t.commands(u, k))
            x = commands.new_zeros(len(commands), commands.size(1) - COUNT, META + 3)
            x[:, 0, :META] = torch.cat(
                [commands[:, :COUNT, :2], history, commands[:, :COUNT, 2:]], -1
            ).flatten(1)
            x[..., META:] = commands[:, COUNT:]
            p = Trace.forward(model, x)
            if k == "split":
                p = p[:, 4::5]
            np.testing.assert_allclose(
                matrix[i] @ history.numpy(), p.numpy(), atol=1e-10
            )
        assert np.max(abs(matrix.sum(-1))) < 1e-12
        if spec == "clock":
            np.testing.assert_allclose(matrix[0], matrix[1], atol=2e-12)
        else:
            assert np.max(abs(matrix[0] - matrix[1])) > 1e-4


def test_frozen_eligible_models_and_unchanged_source_commands(tmp_path):
    for name, n in (("context_basis", 11), ("commission_dev_low", 27)):
        cfg = json.loads(Path(f"configs/{name}.json").read_text())
        assert len(t.eligible(cfg["models"])) == n
    f = tmp_path / "U.csv"
    f.write_text("unexpected")
    with pytest.raises(ValueError, match="pump"):
        t.pump(f)
    p = Path("results/local/inputs/tanks/U.csv")
    if p.exists():
        _, u = t.pump(p)
        assert len(u) == 80
