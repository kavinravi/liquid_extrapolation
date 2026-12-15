import json

import numpy as np
import pytest
import torch

from src.models import Transformer
from src.pilot import ROOT
from src.tasks import generate
from study.data import register_pair
from study.models import ARMS, Hybrid, Relaxation
from study.run import groups, put_data, run

torch.set_num_threads(1)


@pytest.mark.parametrize("arm", ("cfc", "swiglu", "gru"))
def test_equivalent_pilot_arms(arm):
    x = generate("switching", "dt1", 5, 4)[0]
    torch.manual_seed(12)
    model = Hybrid("switching", arm, 16)
    torch.manual_seed(12)
    baseline = Transformer("switching", arm, 16)
    torch.testing.assert_close(model(x), baseline(x), rtol=0, atol=0)


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize(
    "placement,position", [("last", "alibi"), ("both", "none"), ("first", "alibi")]
)
def test_hybrid_shapes_costs_and_causality(arm, placement, position):
    torch.manual_seed(40)
    model = Hybrid("switching", arm, 64, placement, position)
    assert abs(sum(p.numel() for p in model.parameters()) / 84097 - 1) < 0.015
    x, y = generate("switching", "dt2", 3, 9)
    out = model(x)
    assert out.shape == y.shape
    damaged = x.clone()
    damaged[:, 12:, 1] *= -5
    torch.testing.assert_close(out[:, :12], model(damaged)[:, :12])
    torch.testing.assert_close(out[1:2], model(x[1:2]))
    out.square().mean().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())


@pytest.mark.parametrize("mode", ("fixed", "affine", "liquid"))
def test_relaxation_zero_time_and_subdivision(mode):
    torch.manual_seed(42)
    r = Relaxation(8, mode).double()
    x = torch.randn(8, 1, 8, dtype=torch.float64)
    dt = torch.tensor([0.3, 0.0, 0.2], dtype=torch.float64).view(1, 3, 1).expand(8, -1, -1)
    out = r(x.expand(-1, 3, -1), dt)
    torch.testing.assert_close(out[:, 0], out[:, 1], atol=0, rtol=0)
    assert out.abs().max() <= 1
    if mode != "liquid":
        torch.testing.assert_close(out[:, -1:], r(x, dt.sum(1, keepdim=True)), atol=1e-12, rtol=0)


def test_register_twin_generation():
    cases = register_pair(40, 77)
    for key, (x, y) in cases.items():
        if key == "iid64":
            continue
        gap = int(key.split("_g")[1].split("_")[0])
        assert (x[:, -gap:, 2:10].sum(-1) == 1).all()
        assert (x[:, -gap - 1, :2].argmax(-1) == y[:, -1]).all()
    torch.testing.assert_close(cases["len24_g8"][0][:, -9:], cases["len64_g8"][0][:, -9:])
    x, y = cases["len64_g40"]
    xx, yy = cases["len64_g40_flip"]
    assert ((x != xx).sum((1, 2)) == 2).all() and (y[:, -1] != yy[:, -1]).all()


def test_schedule_and_archive(tmp_path):
    plan = json.loads((ROOT / "configs/replication.json").read_text())
    assert sum(len(a) for *_, a in groups(plan)) == 200
    plan.update(tasks=["register"], seeds=[31], arms=["affine"])
    plan["training"].update(steps=4, warmup=1, eval_size=8, width=16, batch_size=4)
    file = tmp_path / "config.json"
    file.write_text(json.dumps(plan))
    run(file, tmp_path, "cpu", 0, 1, 2)
    root = tmp_path / "replication"
    folder = root / "base/register/31/affine"
    record = json.loads((folder / "record.json").read_text())
    with np.load(folder / "training.npz") as a:
        assert a["token_loss"].shape == (4, 4, 24)
        np.testing.assert_allclose(a["token_loss"].mean((1, 2), dtype=np.float64), a["mean"])
        assert a["lr"][0] == plan["training"]["learning_rate"]
    batch = generate("register", "gap2", 8, 31)
    assert put_data(root, {"gap2": batch})["gap2"] == record["data"]["gap2"]
    with np.load(folder / "predictions.npz") as outputs:
        score = (outputs["gap2"][:, -1].argmax(-1) == batch[1][:, -1].numpy()).mean()
        assert record["metrics"]["gap2"]["final"] == score
    run(file, tmp_path, "cpu", 0, 1, 2)
    plan["training"]["width"] = 32
    file.write_text(json.dumps(plan))
    with pytest.raises(RuntimeError, match="Incompatible"):
        run(file, tmp_path, "cpu", 0, 1, 2)
