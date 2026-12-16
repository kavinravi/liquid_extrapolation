import json
from pathlib import Path
import numpy as np
import pytest

from scripts import tank_contrasts as c
from scripts import tank_transfer as t


def example():
    rng = np.random.default_rng(104)
    u = rng.uniform(-1, 1, 16).repeat(5)
    h = rng.normal(size=(11, 10, 2, 12))
    y = rng.normal(size=(11, 10, 2, 3))
    return u, h - h[..., -1:], y


def test_reference_calibrations_are_independent_and_match_split():
    u, h, y = example()
    first = t.references(u, h)
    changed = h.copy()
    changed[:, 1:] *= -1
    changed[:, :, 1] *= 4
    other = t.references(u, changed)
    assert tuple(first) == t.FIXED
    for k, v in first.items():
        assert v.shape == (6, *y.shape)
        np.testing.assert_allclose(v[:, :, 0, 0], other[k][:, :, 0, 0], atol=1e-12)
        np.testing.assert_allclose(v[0], v[1], rtol=1e-6, atol=1e-6)
        assert t.metrics(v, y)["movement"] < 1e-6
    assert t.metrics(first["persist"], y)["hold"] == 1
    slope = t.references(u, np.broadcast_to(np.arange(-11, 1.0), h.shape))["trend"]
    np.testing.assert_allclose(slope, np.broadcast_to([5, 10, 15], slope.shape))


def test_hold_truth_blind_floor_and_leave_outs(monkeypatch):
    u, h, y = example()
    perfect = np.broadcast_to(y, (6, *y.shape))
    blind = np.broadcast_to(y.mean(2, keepdims=True), perfect.shape)
    assert t.metrics(perfect, y)["hold"] == 0
    score = t.metrics(blind, y)
    assert score["hold"] == pytest.approx(score["floor"])
    assert score["hold"] == score["swap"]
    monkeypatch.setattr(
        t, "maps", lambda n: [(11, "example", 1, np.zeros((6, 11, 3, 12)))]
    )
    records, p = t.evaluate(u, h, y, "test")
    assert len(records) == 8 * 22
    assert len(p) == 8
    for k, axis, i in (("run2", 1, 1), ("time25", 0, 2)):
        q = next(r for r in records if r["omit"] == k and r["model"] == "arx")
        expected = t.metrics(np.delete(p["0_arx"], i, axis + 1), np.delete(y, i, axis))
        assert q["hold"] == expected["hold"]


def test_paired_transfer_counts_and_reversal_guards():
    m = t.eligible(
        json.loads(Path("configs/commission_dev_low.json").read_text())["models"]
    )
    cases = list(c.cases(m + ["init_" + k for k in t.RANDOM]))
    assert len(cases) == len(set(cases)) == 6640
    a, b = (np.full((22, 32), v) for v in (0.1, 0.5))
    passed = np.ones_like(a)
    data = {"model": {"hold": a, "floor": b, "passed": passed}}

    def result():
        r = c.compare(data, "model", "model", "hold", "floor")
        c.holm([r])
        return c.direction(r)

    assert result() == 1
    b[4] = 0.09
    assert result() == 0
    b[:] = 0.01
    assert result() == -1
    passed[0, 1] = 0
    assert result() == 0
