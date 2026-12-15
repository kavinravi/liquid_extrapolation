import json

import numpy as np
import pytest
import torch

from scripts.continue_grid import remaining
from scripts.heldout import cases, predict, subgrid, verify_case
from src.evaluate import rollout
from src.tasks import switching_step
from study.models import Hybrid


def toy():
    return cases(
        12,
        680,
        (27, 36),
        ((0.75, 1.25), (1.5, 1.75)),
        ((0.15, 0.35), (0.4, 0.5)),
        ((2, 4), (5, 6)),
    )


def test_generation_and_pairing():
    data = toy()
    for task, batches in toy().items():
        for k, (x, y) in batches.items():
            torch.testing.assert_close((x, y), data[task][k], rtol=0, atol=0)
            if task != "register":
                torch.testing.assert_close(x[:, 1:, : y.shape[2]], y[:, :-1])
    (a, b), (x, y) = data["register"].values()
    assert (a == x[:, :27]).all() and (b == y[:, :27]).all()
    assert (x[:, 24:, :2] == 0).all() and (y[:, 24:] == y[:, 23:24]).all()
    assert torch.equal(
        y[:, 23],
        x[
            torch.arange(len(x)), (x[:, :, :2].sum(-1) * torch.arange(36)).max(1).values.long(), :2
        ].argmax(-1),
    )
    p1, p2 = [x for x, _ in data["pendulum"].values()]
    assert (p1[:, 0, :2] == p2[:, 0, :2]).all() and (p1[..., 2] == p2[..., 2]).all()
    assert (p1[..., 3] < 1.25).all() and (p2[..., 3] >= 1.5).all()
    a, b, c, d = [x for x, _ in data["switching"].values()]
    assert torch.equal(a[..., 1:3], b[..., 1:3]) and torch.equal(c[..., -1], d[..., -1])
    for row in d:
        changes = torch.where(row[1:, 2] != row[:-1, 2])[0] + 1
        dwell = torch.diff(changes, prepend=torch.zeros(1, dtype=changes.dtype))
        assert ((dwell >= 5) & (dwell <= 6)).all()


@pytest.mark.parametrize("folds", [3, 4])
def test_subdivision_integrity(folds):
    x, y = toy()["switching"]["h2"]
    path = subgrid(x, folds)
    assert (path[:, 1:, 0] == 0).all()
    y0 = z = torch.zeros(len(x), dtype=torch.float64)
    history = []
    for event in path.double().unbind(1):
        y0, z = switching_step(y0, z, *event[:, 1:].unbind(-1))
        history.append(y0)
    torch.testing.assert_close(
        torch.stack(history, 1)[:, folds - 1 :: folds], y[..., 0].double(), atol=2e-7, rtol=0
    )
    net = Hybrid("switching", "split_value", 8)
    x[:, 1:, 0] = torch.nan
    torch.testing.assert_close(
        rollout(net, subgrid(x, folds), 1), rollout(net, path, 1), atol=0, rtol=0
    )


@pytest.mark.parametrize(
    "task,arm", [("register", "gru"), ("pendulum", "cfc"), ("switching", "liquid")]
)
def test_scoring_and_tamper(tmp_path, task, arm):
    batches = toy()[task]
    cfg = dict(task=task, width=8, placement="last", position="alibi")
    src = tmp_path / "weights.pt"
    torch.save(Hybrid(task, arm, 8).state_dict(), src)
    folder = tmp_path / "pred"
    result = predict(dict(config=cfg, arm=arm), src, batches, folder, "cpu")
    targets = {k: y.numpy() for k, (_, y) in batches.items()}
    verify_case(folder, targets, result)
    if task == "switching":
        with np.load(folder / "substeps.npz") as traces:
            p = traces["h1"][:, 2::3].astype(np.float64)
            assert result["metrics"]["h1_fine"]["rollout"] == pytest.approx(
                np.mean((p - targets["h1"]) ** 2) ** 0.5
            )
    result["files"]["predictions.npz"] = "tamper"
    with pytest.raises(AssertionError):
        verify_case(folder, targets, result)


def test_continue_skips_only_verified_numerical_failures(tmp_path):
    base = tmp_path / "group" / "a"
    base.mkdir(parents=True)
    failure = base / "error.json"
    entry = dict(
        arm="a", config={}, hashes={}, error="for gradients from `parameters` is non-finite"
    )
    failure.write_text(json.dumps(entry))
    assert list(remaining(tmp_path, "group", {}, ["a", "b"], {})) == ["b"]
    failure.write_text(json.dumps(entry | {"error": "failed load"}))
    with pytest.raises(AssertionError):
        list(remaining(tmp_path, "group", {}, ["a", "b"], {}))


def test_confirmatory_family_does_not_use_development_scores():
    from scripts.confirmation_results import comparisons

    rows = [
        dict(
            task=t,
            arm=a,
            seed=i,
            id=1.0,
            ok=True,
            h1=0.99 if t == "register" else 0.01,
            h2=0.99 if t == "register" else (0.01 if a == "liquid" else 0.03),
            d1=1000,
            d2=1000,
            variant="long_fit",
        )
        for t in ("register", "pendulum", "switching")
        for a in ("swiglu", "affine", "gru", "liquid", "cfc")
        for i in range(12)
    ]
    tests = comparisons(rows)
    assert len(tests) == 12 and sum(bool(r["confirmed"]) for r in tests) == 6
    assert min(r["p_holm"] for r in tests) == pytest.approx(12 * 2 / 4096)
    rows[-13]["ok"] = False
    assert sum(bool(r["confirmed"]) for r in comparisons(rows)) == 3


def test_reference_rescore():
    from scripts.heldout import verify_reference
    from src.evaluate import references

    for task, batches in toy().items():
        x, y = batches["h1"]
        refs = references(task, x, y)
        verify_reference(task, x.numpy(), y.numpy(), refs)
        if task != "register":
            refs["persistence"]["rollout_rmse"] *= 1.001
            with pytest.raises(AssertionError):
                verify_reference(task, x.numpy(), y.numpy(), refs)
