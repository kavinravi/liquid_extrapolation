import json

import numpy as np
import pytest
import torch

import signed as sg
from harness.plan import load_config
from scripts import signed_controls as ctr
from scripts import signed_library as lib
from scripts import signed_validation as val
from src.pilot import ROOT


def test_readout_library_and_vectorization():
    with sg.installed(), torch.no_grad():
        cfg = load_config(ROOT / "configs/signed_replication.json")
        task, seed = "signed_mix0", 981
        x = sg.generate(task, seed, 6, "uneven")[0].astype(float)
        nets = {}
        expected = []
        for arm, spec in cfg["models"].items():
            net = lib.initialize(sg.TASKS[task], spec, 32, seed, "cpu")
            if not isinstance(getattr(net, "base", None), sg.Scalar):
                continue
            if hasattr(net.score, "exponent"):
                net.score.exponent.fill_(0.14)
            w = json.dumps({k: v.tolist() for k, v in net.state_dict().items()})
            net.double()
            r, c = net.base.coefficients()
            nodes, mass, t = lib.grid(task, 64)
            q = np.sqrt(mass @ (net.score(nodes).numpy().ravel() - sg.G * t) ** 2)
            z = dict(
                trial="trial",
                id_ok="True",
                attempt="1",
                weights=w,
                rate=float(r),
                strength=float(c),
                power=float(net.score.power()),
                score_rmse=q,
            )
            nets[arm] = lib.scalar(task, seed, arm, cfg, z, z)
            expected.append(net(torch.from_numpy(x)).numpy())
        assert len(nets) == 16
        np.testing.assert_allclose(
            lib.forecasts(nets, x[..., 4:6], x[..., -1], x[..., 0]),
            np.concatenate(expected, -1),
            atol=2e-13,
            rtol=0,
        )
        np.testing.assert_allclose(
            val.oracle(task, x[..., 4:6], x[..., -1], x[..., 0]),
            sg.posterior(task, x),
            atol=1e-14,
            rtol=0,
        )
        pairs = list(ctr.comparisons(cfg["models"]))
        assert len(set(pairs)) == len(pairs) == 34


def test_endpoint_extrapolation_penalties():
    params = np.array([[0.25, 0.5, 0.75], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
    x = np.ones((8, 2, 3))
    y = np.ones((8, 2))
    v = val.criterion(x, y, params, 16, 0.5, 1.0)
    assert v[0] == v[1] == v[2]
    v = val.criterion(x, y, params, 4096, 0.5, 1.0)
    assert v[0] < v[1] < v[2]
    params[1:, 0] = [2.0, 2.0]
    z = val.criterion(x, y, params, 4096, 0.5, 1.0)
    assert z[0] - v[0] == pytest.approx(1 / 64 + 9 / 128)


def test_selection_splits_and_privileged_information(monkeypatch):
    task = "signed_curve2"
    rng = np.random.default_rng(724)
    nets = {
        str(i): dict(
            weights=rng.normal(size=36) * 0.18,
            power=rng.uniform(0.25, 0.75),
            rate=1.0,
            strength=1.0,
        )
        for i in range(22)
    }
    monkeypatch.setattr(val, "BUDGETS", (1024, 4096))
    data, rows = val.validation(task, 331, 0, nets)
    assert len(rows) == 80
    xy = (data["draws"][:2].transpose(1, 2, 0) * 2 - 1).astype(np.float32).astype(float)
    expected = val.estimates(xy, data["sign"], data["key"], 64)
    xy[32:] = 0
    for a, b in zip(val.estimates(xy, data["sign"], data["key"], 64), expected, strict=True):
        np.testing.assert_array_equal(a, b)
    # Give the scoring references an incorrect oracle, holding the observations fixed.
    monkeypatch.setattr(
        lib, "sample", lambda *args: dict(data, xy=(data["draws"][:2].transpose(1, 2, 0) * 2 - 1))
    )
    monkeypatch.setitem(sg.SYSTEMS, task, ("mix", 4.0, 0.3))
    other, _ = val.validation(task, 331, 0, nets)
    for n in val.LENGTHS:
        name = f"scores_1024_{n}"
        np.testing.assert_array_equal(data[name][:3], other[name][:3])
        assert not np.allclose(data[name][3:], other[name][3:])


def test_evaluation_membership_and_seed_aggregation(monkeypatch):
    monkeypatch.setattr(val, "LENGTHS", (16,))
    tests = [dict(n=16, model=str(i), error=21 - i, sign_loss=0) for i in range(22)]
    rows = [
        dict(task="toy", seed=s, rep=r, labels=128, n=16, library=lib, rule=rule, model=str(r))
        for s in range(16)
        for r in range(8)
        for lib in val.LIMITS
        for rule in val.RULES
    ]
    val.attach(rows, tests)
    result = list(val.summarize(rows))
    assert len(result) == 10 and all(r["transfer"] == 17.5 for r in result)
    assert {r["library"]: r["other"] for r in result if r["control"] == "minimum"} == {
        "neural": 6,
        "all": 0,
    }
    with pytest.raises(ValueError, match="repeat"):
        list(val.summarize(rows[1:]))
