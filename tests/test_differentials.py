import numpy as np
import pytest
import torch

from contexts import COUNT, META, Prompt
from differentials import (
    EDGES,
    ENDS,
    Gap,
    TASKS,
    difference,
    installed,
    paired_scores,
    partners,
    rapid,
    rapid_bank,
    relative,
)
from harness import evaluation
from harness.tasks import validate_bank


def test_ring_uses_every_device_once_each_way():
    np.testing.assert_equal(np.sort(EDGES), np.arange(24))
    types = np.repeat(np.arange(4), [5, 3, 7, 9])
    np.testing.assert_equal(types[EDGES], types)
    assert (EDGES != np.arange(24)).all()
    owners = np.repeat(np.arange(24), np.arange(2, 26))
    c = np.zeros(len(owners), dtype=int)
    c[np.cumsum(np.arange(2, 26)) - 1] = 1
    idx = partners(owners, c, "ordinary")
    np.testing.assert_equal(c[idx], c)
    np.testing.assert_equal(owners[idx], EDGES[owners])
    np.testing.assert_equal(idx, partners(owners, c, "ordinary"))
    with pytest.raises(ValueError):
        partners(owners[:-1], c[:-1], "ordinary")


def test_signed_inputs_are_differences_only():
    x, y = relative((torch.randn(8, 4, META + 3), torch.randn(8, 4, 1)))
    original = x.clone()
    a, b = np.arange(4), np.arange(4, 8)
    with pytest.raises(ValueError):
        difference(x, y, a, b)
    x[b] = x[a]
    x[b, 0, 2:META:4] = original[b, 0, 2:META:4]
    v, w = difference(x, y, a, b)
    assert torch.equal(v[::2, :, META:], v[1::2, :, META:])
    assert not v[:, 0, 1:META:4].any() and not v[..., META + 1].any()
    assert torch.equal(v[::2, 0, 2:META:4], -v[1::2, 0, 2:META:4])
    assert torch.equal(w[::2], y[a] - y[b]) and torch.equal(w[::2], -w[1::2])
    x[a, 0, 0] += 1
    with pytest.raises(ValueError):
        difference(x, y, a, b)


def test_rapid_packing_cannot_access_future(tmp_path):
    p = tmp_path / "bad"
    p.write_bytes(b"")
    with pytest.raises(ValueError, match="archive"):
        rapid(p)
    v = np.tile(ENDS[None, :] / 1000, (4, 1))
    u = np.arange(len(ENDS))
    x, y = rapid_bank(v, u)
    v[:, COUNT:] += 5
    xx, yy = rapid_bank(v, u)
    assert torch.equal(x, xx) and not torch.equal(y, yy)
    assert x[0, :, -1].tolist() == [1 / 8, 3 / 8, 1 / 8, 3 / 8]
    assert x[0, 0, 3:META:4].sum() * 8 == 9
    assert not x[:, 0, META - 2].any()
    np.testing.assert_allclose(y[0, :, 0], [0.1, 0.4, 0.5, 0.8])
    np.testing.assert_allclose(rapid_bank(v + 1, u)[0], x, atol=1e-6)


def test_odd_projection_order_and_edge_means():
    cells = np.array([0, 0, 0, 1])
    v = np.array([1, -1, -1, 4.0])[:, None, None].repeat(4, axis=1)
    y = np.stack([v, -v], 1).reshape(-1, 4, 1)
    z = paired_scores(y, y, cells, v)
    assert z["rmse"] == z["odd"] == z["order"] == z["discrepancy"] == 0
    assert z["zero"] == 250
    for p in (np.zeros_like(y), np.ones_like(y), y.repeat(2, 0)[: len(y)]):
        r = paired_scores(p, y, cells, v)
        assert r["odd"] == r["zero"] <= r["rmse"]
        assert r["order"] == r["odd_order"] == 0.5
    assert paired_scores(-y, y, cells, v)["order"] == 1
    assert paired_scores(y + 2, y, cells, v)["odd"] == 0
    with pytest.raises(ValueError):
        paired_scores(y, y + 1, cells, v)


def test_task_on_artificial_records(monkeypatch):
    code = np.repeat(np.arange(4), 24)
    owner = np.tile(np.arange(24), 4)
    v = np.random.default_rng(17).normal(size=(len(code), 121))
    u = np.tile(np.r_[0, np.repeat(np.arange(30) % 2, 4)], (8, 1))
    groups = {g: (owner, code, v) for g in ("train", "id", "ordinary")}
    groups["novel"] = (owner, code + 4, v)
    monkeypatch.setattr("differentials.records", lambda: (u, groups))
    monkeypatch.setattr(
        "differentials.rapid", lambda _: (owner, code, v[:, :16], np.zeros(16))
    )
    monkeypatch.setenv("RAPID_FILE", "artificial")
    with installed():
        t = TASKS["gap_transfer"]
        assert isinstance(t, Gap)
        for size in (4, 768):
            data = t.batches(1, size, 32)
            validate_bank(t, data)
            z = evaluation.evaluate(Prompt(t, 8, spec="gru", blind=True), t, bank=data)
            for g in ("gap_ordinary", "gap_novel", "gap_rapid"):
                assert z.metrics[g]["order"] == 0.5
                assert z.metrics[g]["rmse"] >= z.metrics[g]["zero"] - 1e-8
        with pytest.raises(ValueError):
            t.batches(1, 400)
        assert set(TASKS["gap_cal"].batches(1, 4, 4)) == {"id", "train"}


@pytest.mark.parametrize("spec", ["swiglu", "liquid", "standalone_gru"])
@pytest.mark.parametrize("rule", ["project", "ridge"])
def test_trace_layer_is_linear_on_the_measurement_history(spec, rule):
    from differentials.models import Trace

    with installed():
        task = TASKS["gap_cal"]
        t = Trace(task, 8, spec=spec, rule=rule).double()
        torch.manual_seed(93)
        x = torch.randn(4, 8, META + 3, dtype=torch.float64)
        x[..., -1] = 0.25
        x[:, 0, 3:META:4] = 0.125
        dx = x.clone()
        k = slice(2, META, 4)
        dx[:, 0, k] = torch.randn(4, COUNT, dtype=torch.float64)
        shifted = x.clone()
        shifted[:, 0, k] += 3
        z = x.clone()
        z[:, 0, k] = x[:, 0, k] - dx[:, 0, k]
        torch.testing.assert_close(t(shifted), t(x), rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(t(z), t(x) - t(dx), rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(t(x)[:, :3], t(x[:, :3]))
        t(x).square().mean().backward()
        assert all(
            p.grad is not None and p.grad.isfinite().all() for p in t.parameters()
        )
        with pytest.raises(ValueError):
            Trace(task, 8, spec=spec, rule="unknown")
