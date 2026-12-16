"""Checks on early checkpoints and simulated decisions only."""

import io
import json
import os
from itertools import product


import numpy as np
import pytest
import torch

from early import Predictor, installed
from harness import TASKS
from scripts import (
    learning_contrasts as c,
    learning_data as data,
    learning_transfer as m,
)


def test_streamed_infinite_loss_and_split_tokens():
    text = json.dumps(
        {
            "task": {"0": {"loss": float("inf")}, "1": {"value": 3}},
            "other": {"3": {"value": 0}},
        }
    )

    class Short(io.BytesIO):
        def read(self, n=-1):
            return super().read(min(n, 3))

    assert list(data.records(Short(text.encode()))) == [
        ("task", 0, {"loss": float("inf")}),
        ("task", 1, {"value": 3}),
        ("other", 3, {"value": 0}),
    ]
    for bad in (text[:-1], text + "!"):
        with pytest.raises(ValueError):
            list(data.records(io.BytesIO(bad.encode())))


def test_archive_validation_and_complete_prefix(tmp_path):
    fake = tmp_path / "lc.zip"
    fake.write_bytes(b"x")
    with pytest.raises(ValueError, match="archive"):
        data.read(fake, (5,))
    pair = data.pairs()
    np.testing.assert_array_equal(np.sort(pair.ravel()), np.arange(data.RUNS))
    path = os.environ.get("LCBENCH_FILE")
    if not path:
        pytest.skip("Set LCBENCH_FILE to check original prefix")
    names, a = data.read(path, (5, 10, 20))
    assert len(names) == 35
    gaps = data.gaps(a)
    np.testing.assert_array_equal(gaps, a[:, pair[:, 0]] - a[:, pair[:, 1]])
    mask = data.close(gaps[..., 1:])
    assert mask.sum() == 4698 and mask.sum(1).min() == 28 and mask.sum(1).max() == 391


@pytest.mark.parametrize("arm", ["liquid_const", "mlp", "swiglu"])
@torch.inference_mode()
def test_reader_conventions_and_query(arm):
    torch.manual_seed(5501)
    with installed():
        net = Predictor(TASKS["early_test"], 16, arm=arm, odd=True).eval().double()
    inputs = m.inputs(np.array([[[2.0, 1.0], [4.0, -3.0], [1.0, 2.0]]]))
    np.testing.assert_allclose(inputs[0, 0, 0], [0.4, -0.2])
    pred, _ = m.neural(net, inputs, batch=2)
    for p in pred.values():
        np.testing.assert_allclose(p[..., 0], -p[..., 1], atol=1e-14)

    def forecast(t):
        x = torch.tensor([[[0.4, 0.0, 0.2], [-0.2, 1.0, t - 0.2]]], dtype=torch.double)
        return net(x)[0, 1].numpy()

    u = forecast(0.4)
    assert pred["project"][0, 0, 0] == pytest.approx(u[0] + 4 * u[1])
    assert pred["direct"][0, 0, 0] == pytest.approx(forecast(0.8)[0])


def test_decision_metrics_ties_and_mirroring():
    history = np.array([[[4, 2], [2, 1], [-3, 2], [0, 0], [1, 1]]], float)
    true = np.array([[-2, 3, 0, 1, 0]], float)
    pred = np.array([[[1, -1], [1, 1], [1, -1], [0, 0], [1, -1]]], float)
    out = dict(m.statistics(history, true, pred))
    assert out["close"]["n"][0] == 2
    assert out["close"]["flip"][0] == out["close"]["stable"][0] == 1
    assert out["close"]["error"][0] == 1.5
    assert out["close"]["loss"][0] == 3.5
    assert out["rest"]["loss"][0] == 0.5
    assert out["rest"]["ties"][0] == 1
    for key in out["all"]:
        assert out["all"][key] == out["close"][key] + out["rest"][key]
    inv = dict(m.statistics(-history, -true, pred[..., ::-1]))
    for key in out:
        for name, v in out[key].items():
            np.testing.assert_array_equal(inv[key][name], v)


def test_historical_weight_uses_opposite_pairs():
    x = np.zeros((1, 1000, 3))
    x[:, :, :2] = [4, 2]
    x[:, :500, 2] = -1
    x[:, 500:, 2] = 4
    outputs = {name: (p, e) for name, p, e in m.fixed(x)}
    p, aux = outputs["past"]
    np.testing.assert_array_equal(aux["weight"][:, 0], [1.1, 0.0])
    np.testing.assert_array_equal(p[:, :500, 0], -1)
    np.testing.assert_allclose(p[:, 500:, 0], 6.2)
    for name, r in zip(m.FIXED[:-1], (4.0, 8.0, 6.0, 5.0), strict=True):
        np.testing.assert_array_equal(outputs[name][0][:, 500:, 0], r)


def test_synthetic_limits_and_baseline_counts():
    with torch.inference_mode():
        values = list(m.numerical(31802, np.ones((1, 5, 2, 2))))
    assert [v[0] for v in values] == ["least_squares", "nearest"]
    assert all(v.shape == (1, 5, 2) and np.isfinite(v).all() for _, v, _ in values)
    assert len(m.INIT) == 4
    models = json.loads((c.ROOT / "configs/early_a.json").read_text())["models"]
    assert set(m.INIT) <= models.keys() and len(models) == 16


def test_learner_family_and_guards():
    rows = {}
    tasks = list(range(35))
    methods = list(m.FIXED) + [str(i) for i in range(42)]
    counts = {"close": 100, "rest": 900, "all": 1000}
    truth = {(g, t): (counts[g], 0, 0, 0, 0, 0) for g, t in product(m.PANELS, tasks)}
    for g, method in product(m.PANELS, methods):
        rows[g, method] = {
            k: np.full((32, 35), 0.1 if g == "close" and method == "0" else 0.3)
            for k in m.METRICS
        } | dict(passed=np.ones(32, int))
    means, by, tests = c.summarize(rows, methods, truth, tasks)
    assert (
        len(tests)
        == len({(r["model"], r["panel"], r["control"], r["metric"]) for r in tests})
        == 6510
    )
    assert len(by) == 35 * len(means) == 35 * 3 * 47
    assert next(r for r in means if r["model"] == "0")[
        "guarded_error"
    ] == pytest.approx(0.28)
    interaction = next(
        x for x in tests if x["panel"] == "interaction" and x["model"] == "0"
    )
    assert interaction["direction"] == 1
    assert c.direction(interaction | dict(better=22)) == 0
    assert c.direction(interaction | dict(qualified=31)) == 0
    assert c.direction(interaction | dict(loo_min=-0.1)) == 0
