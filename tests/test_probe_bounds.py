"""Test the forecast export, the three possible statuses and independent reference fits."""

import json

import numpy as np
import pytest

from probes import TICKS, observations, simulate
from scripts.check_curve import DEN
from scripts.curve_panel import curvature, read
from scripts.probe_bounds import bound, cases, classical, rebuild, summary
from scripts.probe_curve import DEST, TIMES
from scripts.probe_export import compact
from scripts.probe_physical import chosen, fit, response
from scripts.sweep_audit import tasks
from harness import TASKS


def test_observations_and_reconstruction():
    d = json.loads((DEST / "model.json").read_text())
    result = rebuild(classical("probe_three", 142))
    assert result["result"] == "pass"
    assert result["gain"] == "pass"
    assert (
        result["upper"]
        == json.loads((DEST / "certificate.json").read_text())["endpoint"] / DEN
    )
    assert rebuild(classical("probe_noisy", 156426))["result"] == "unavailable"
    assert bound([0] * 4, 1, d["weights"][-1])["result"] == "gain_fail"
    no = bound(d["commands"], d["threshold"], [0] * 5)
    assert no["result"] == "fail" and no["gain"] == "pass"
    with pytest.raises(ValueError):
        bound([1, 2, 3, 4000], 0, [0] * 5)
    with pytest.raises(ValueError):
        bound(d["commands"], d["threshold"], [0, 2**50, 0, 0, 0])


def test_split_prediction_and_case_labels():
    with tasks("probe_three"):
        b = TASKS["probe_three"].batches(2, 4)
        truth = {k: y.numpy() for k, (_, y) in b.items()}
        x = compact(truth)
        assert x.shape == (6, 150)
        np.testing.assert_array_equal(x[:4], truth["four"][0])
        np.testing.assert_allclose(x[4], x[5], atol=1e-7, rtol=0)
        z = list(cases("probe_three", "teacher", 2, x))
        assert len(z) == 4 and all(rebuild(row)["result"] == "pass" for row in z)
        assert all(r["pass"] == 1 for r in summary([r | rebuild(r) for r in z]))
        assert TICKS[-1] == 2400


def test_pole_recovery():
    ts, z = observations("probe_nine", 1)
    keep = [0, 9, 15, 77, 104, 125, 149]
    p = chosen(fit(ts, z[:, :, keep], "wide"))
    y = simulate(np.ones((1, 1)), np.array([[2.4]]))[0, 0, keep]
    np.testing.assert_allclose(response(2.4, p[:, 1], p[:, 2]), y, atol=2e-6, rtol=0)
    assert (p[:, 2] == 0).sum() == 2


def test_curve_panel_against_signed_noise():
    """Off-grid rates and times, worst noise signs for the interpolated slopes."""
    models = json.loads((DEST.parent / "probe_physical_rules.json").read_text())
    certs = read("physical_curves")
    assert len(models) == len(certs) == 20
    ts = np.array(TIMES) / 1000
    rng = np.random.default_rng(156502)
    a = rng.uniform(0.4, 6, 4096)
    b = rng.uniform(1, 3.6, 4096)
    b[::4] = 0
    b[1:14:4] = a[1:14:4] = 1.74
    step = response(np.array([0.325, 0.65, 0.975, 1.3]), a[:, None], b[:, None])
    truth_time = np.r_[ts, (ts[:-1] + ts[1:]) / 2]
    truth = response(truth_time, a[:, None], b[:, None])
    for m, row in zip(models, certs, strict=True):
        w = np.array(m["weights"]) / 100000
        z = np.vstack((w, (w[:-1] + w[1:]) / 2))
        changes = np.diff(np.array(m["commands"]) / 1000, prepend=0)
        v = np.stack([step[:, :i] @ changes[:i][::-1] for i in range(1, 5)], axis=1)
        error = np.abs(z[:, 0] + v @ z[:, 1:].T - truth) + 0.005 * np.abs(z[:, 1:]).sum(
            1
        )
        assert error.max() <= float(row["upper"])
    for t in ts[:-1]:
        assert (
            0
            < curvature(round(t * 1000), round(t * 1000) + 1)
            <= 36 * DEN // 8 // 1000000
        )
