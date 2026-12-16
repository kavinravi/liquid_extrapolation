import json
from pathlib import Path

import numpy as np
import pytest
import torch

from basisfit import Basis
from commission import installed
from contexts import COUNT
from dwell import Interval
from harness import TASKS
from scripts import rig_transfer as r
from scripts import frozen
from scripts.rig_data import records


def example(d=2):
    rng = np.random.default_rng(196)
    u = rng.uniform(-1, 1, (20, d)).repeat(rng.integers(1, 6, 20), axis=0)
    y = rng.standard_normal(u.shape)
    return u, y, tuple(r.windows(u, y, q) for q in (False, True))


def test_windows_are_causal_and_aligned():
    u, y, (held, dense) = example()
    for a, dt, h, truth, edge in (held, dense):
        for i, ix in enumerate(edge):
            np.testing.assert_array_equal(a[i], u[ix[:-1]])
            np.testing.assert_array_equal(h[i], y[ix[1 : COUNT + 1]] - y[ix[COUNT]])
            np.testing.assert_array_equal(truth[i], y[ix[COUNT + 1 :]] - y[ix[COUNT]])
            for j in range(len(ix) - 1):
                assert np.all(u[ix[j] : ix[j + 1]] == a[i, j])
        assert np.all(dt > 0) and edge[-1, -1] == len(y) - 1
    np.testing.assert_array_equal(held[3], dense[3])
    np.testing.assert_array_equal(held[1][:, COUNT:], dense[1][:, COUNT:])
    assert (np.diff(dense[-1][:, : COUNT + 1]) == 1).all()
    with pytest.raises(ValueError):
        r.windows(u[:6], y[:6])
    y[-1] += 1
    u[-1] += 2
    changed = r.windows(u, y)
    for k in (0, 1, 2, 4):
        np.testing.assert_array_equal(changed[k], held[k])


@pytest.mark.parametrize("d", [2, 4])
@pytest.mark.parametrize("spec", ["swiglu", "gru", "lag"])
@torch.inference_mode()
def test_multi_input_closed_form_agrees_with_channelwise_calibration(d, spec):
    torch.manual_seed(197)
    with installed():
        task = TASKS["commission_test"]
        net = (
            (
                Interval(task, 12, cell="lag")
                if spec == "lag"
                else Basis(task, 12, spec=spec)
            )
            .eval()
            .double()
        )
        _, _, data = example(d)
        pred = r.predictions(data, net)["net"]
        for k, condition in enumerate(r.CONDITIONS):
            u, t, h = r.schedule(data, condition)
            pieces = []
            for column in u.transpose(2, 0, 1):
                x = np.stack((column, np.zeros_like(column), t), -1)
                pieces.append(net.features(torch.from_numpy(x)).numpy())
            f = np.concatenate(pieces, axis=-1)
            if condition == "split":
                f = np.concatenate((f[:, :COUNT], f[:, COUNT + 3 :: 4]), 1)
            for i, (x, y) in enumerate(zip(f, h, strict=True)):
                a = x[:COUNT] - x[:COUNT].mean(0)
                w = np.linalg.solve(
                    a.T @ a + 0.001 * a.shape[1] * np.eye(a.shape[1]), a.T @ y
                )
                expected = (x[COUNT:] - x[COUNT - 1]) @ w
                np.testing.assert_allclose(pred[k, i], expected, atol=1e-10)


def test_roles_and_causality():
    _, _, data = example()
    refs = r.predictions(data, None)
    changed = tuple(tuple(v.copy() for v in part) for part in data)
    for x, _, h, y, _ in changed:
        y[:] *= 2
        h[:, :, 1] += 8 * np.arange(COUNT)
        x[:, -1] *= -1
    other = r.predictions(changed, None)
    assert set(refs) == set(r.FIXED)
    for k, v in refs.items():
        np.testing.assert_allclose(v[:, :, :2, 0], other[k][:, :, :2, 0], atol=1e-10)
        np.testing.assert_allclose(v[0], v[2], atol=2e-7)
    static = refs["static"]
    np.testing.assert_allclose(static[r.CONDITIONS.index("previous")], 0, atol=1e-12)
    y = data[0][3]
    assert r.metrics(refs["persist"], y)["hold"] == pytest.approx(1)
    scale = (y**2).mean((0, 1))
    common = np.average(y, axis=2, weights=1 / scale)[..., None]
    blind = r.metrics(np.broadcast_to(common, static.shape), y)
    assert blind["hold"] == pytest.approx(blind["floor"])
    assert (
        blind["hold"]
        <= r.metrics(np.broadcast_to(y.mean(axis=2, keepdims=True), static.shape), y)[
            "hold"
        ]
    )
    assert r.metrics(np.broadcast_to(y, static.shape), y)["hold"] == 0


def test_original_inputs_if_present_and_refuse_changed_file(tmp_path):
    (tmp_path / "cstr24.xlsx").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="thermal"):
        list(records(tmp_path))
    p = Path("results/local/inputs")
    if not (p / "pressure/release2.zip").is_file() or not (p / "cstr24.xlsx").is_file():
        return
    designs = dict(records(p))
    assert tuple(designs) == r.NAMES
    for (x, y), n in zip(designs.values(), [15, 156, 124, 123], strict=True):
        u, t, h, _, _ = r.windows(x, y)
        assert len(h) == n
        np.testing.assert_allclose(np.median(t[:, :COUNT], axis=1), 0.25)
        assert np.all(np.linalg.matrix_rank(u[:, :COUNT] - u[:, 0:1]) == u.shape[-1])


def test_replay_and_corruption(tmp_path, monkeypatch):
    monkeypatch.setattr(frozen, "read_manifest", lambda root: dict(identity="fake"))

    def small(root, meta):
        for i in range(512):
            yield dict(seed=i, model="unit", passed=1, trial="a", weights="b"), True

    monkeypatch.setattr(frozen, "encoders", small)

    def apply(seed, net):
        return [dict(test=seed), dict(test=seed, extra=1)], dict(
            pred=np.array([float(seed)])
        )

    out = tmp_path / "unit"
    for record in (True, False):
        frozen.run(tmp_path, out, record, [], apply)
    with pytest.raises(FileExistsError):
        frozen.run(tmp_path, out, True, [], apply)
    assert len(json.loads((out / "receipt.json").read_text())["runs"]) == 513
    np.savez(out / "raw/0_unit.npz", pred=[1])
    with pytest.raises(AssertionError):
        frozen.run(tmp_path, out, False, [], apply)


def test_panels_cannot_hide_a_reversed_flow_condition():
    from scripts import rig_contrasts as c

    cfg = json.loads(Path("configs/commission_dev_low.json").read_text())
    methods = frozen.methods(cfg["models"])
    keys = list(c.cases(methods))
    assert len(keys) == len(set(keys)) == 5264
    data = {}
    for s in c.SEEDS:
        for q in r.OMIT:
            for j, record in enumerate(r.NAMES[1:]):
                data["model", s, record, q] = dict(
                    hold=0.05 if not j else 0.52, dense=0.5, passed=1
                )
    row = c.grouped(data, "model", r.NAMES[1:])
    assert row["hold"].shape == (8, 32)
    test = c.compare({"model": row}, "model", "model", "hold", "dense")
    c.holm([test])
    assert test["benefit"] > 0 and test["loo_min"] < 0 and not c.direction(test)


def test_receipt_matches_verified_training_record(tmp_path, monkeypatch):
    from scripts.compare import write_csv
    from study.run import file_hash

    monkeypatch.setattr(frozen, "BLOCKS", dict(commission_a=(23,)))
    monkeypatch.setattr(frozen, "methods", lambda models: ["x"])
    src = tmp_path / "commission_a"
    (src / "report").mkdir(parents=True)
    plan = dict(
        identity="example", config=dict(tasks=[frozen.TASK], models={}, seeds=[23])
    )
    (src / "plan.json").write_text(json.dumps(plan))
    fit = dict(
        seed=23,
        task=frozen.TASK,
        model="x",
        status="ok",
        attempt=1,
        trial="t",
        study_id="example",
        id_ok=True,
    )
    write_csv(src / "report/trials.csv", [fit])
    rows = [
        dict(seed=0, model="reference", trial="", passed=1, weights=""),
        dict(seed=23, model="x", trial="t", passed=1, weights="a" * 64),
    ]
    path = tmp_path / "rig_a_scores.csv"
    write_csv(path, rows)
    meta = dict(
        study="example",
        scores=file_hash(path),
        sources={"frozen.py": file_hash(Path(frozen.__file__))},
        runs=[v | dict(seconds=1, sha256="a" * 64) for v in rows],
    )
    (tmp_path / "rig_a_receipt.json").write_text(json.dumps(meta))
    assert len(list(frozen.verified(tmp_path, "rig", "commission_a", []))) == 2
    write_csv(src / "report/trials.csv", [fit | {"id_ok": False}])
    with pytest.raises(ValueError, match="training record"):
        list(frozen.verified(tmp_path, "rig", "commission_a", []))
