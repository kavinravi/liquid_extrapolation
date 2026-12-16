import json

import numpy as np
import pytest
import torch

from basisfit import Basis
from commission import installed
from dwell import Interval
from harness import TASKS
from scripts import sensing_contrasts as c, sensing_transfer as s


@pytest.mark.parametrize("law", s.LAWS)
def test_orthogonal_requests_and_timestamp_bounds(law):
    h, q, p, w, e = s.experiment(3001, 17)
    x, y = s.truth(law, h, q, p)
    np.testing.assert_array_equal(q["split"][0][:, :, ::2], q["long"][0])
    for k in s.GRIDS:
        np.testing.assert_allclose((y[k][:, 0] * y[k][:, 1]).sum(-1), 0, atol=1e-12)
        r = s.correlations(x, y[k])
        assert np.max((r * r).sum(1)) <= 1 + 1e-12
        assert np.min(s.error(np.abs(r)).mean(1)) >= 0.25 - 1e-12
        assert np.min(s.loss(np.abs(r)).mean(1)) >= s.BLIND_LOSS - 1e-12
        # With the true signal dictionary the selection and sign attain the timestamp oracle.
        a = x * np.sqrt(2 * 0.001) / s.NOISE
        outcome, _ = s.risk(x, y[k], s.design(a, y[k]), w, e)
        assert outcome["error"] == pytest.approx(outcome["oracle"], abs=1e-13)
        assert outcome["loss"] == pytest.approx(outcome["oracle_loss"], abs=1e-13)


def test_expected_error_and_loss_by_independent_simulation():
    rng = np.random.default_rng(62004)
    h, q, p, w, e = s.experiment(3002, 1)
    x, y = s.truth("difference", h, q, p)
    v = y["long"]
    rule = s.policy("cascade", h, q)["long"]
    j, _, a, b = rule
    r, _ = s.risk(x, v, rule, w, e)
    coeff = np.zeros_like(a[0])
    coeff[np.arange(2), j[0]] = a[0, np.arange(2), j[0]]
    weights = rng.normal(size=(150000, 2))
    measured = weights @ x[0].T + s.NOISE * rng.normal(size=(len(weights), s.COUNT))
    true = weights @ v[0].T
    missed = true * (measured @ coeff.T) < 0
    absolute = np.abs(true) * missed
    assert r["error"] == pytest.approx(missed.mean(), abs=0.005)
    assert r["loss"] == pytest.approx(absolute.mean() / np.abs(true).mean(), abs=0.005)
    assert r["cost"] == pytest.approx(absolute.mean(), abs=0.001)
    assert r["all"] == pytest.approx((true * (measured @ b[0].T) < 0).mean(), abs=0.005)


@pytest.mark.parametrize("tag", ["swiglu", "liquid", "lag"])
@torch.inference_mode()
def test_independent_readout_and_covariance(tag):
    torch.manual_seed(3012)
    with installed():
        task = TASKS["commission_test"]
        net = (
            (
                Interval(task, 12, cell="lag", both=True)
                if tag == "lag"
                else Basis(task, 12, spec=tag)
            )
            .eval()
            .double()
        )
    h, q, *_ = s.experiment(3004, 2)
    x = s.encode(net, *h) - s.encode(net, np.zeros_like(h[0]), h[1])
    j, gain, coef, all_map = s.policy(net, h, q)["long"]
    # Compute each input separately, with no assumption of oddness of the network.
    u, dt = q["long"]
    rows = []
    for k in range(2):
        a = np.stack((u[0, ..., k], np.zeros_like(dt[0]), dt[0]), -1)
        rows.append(net.features(torch.from_numpy(a))[:, -1].numpy())
    pred = np.concatenate(rows, -1)
    v = pred[::2] - pred[1::2]
    d = x.shape[-1]
    reg = 0.001 * d
    full = v @ np.linalg.solve(x[0].T @ x[0] + reg * np.eye(d), x[0].T)
    np.testing.assert_allclose(full, all_map[0], atol=1e-11)
    for i in range(s.COUNT):
        a = x[0, i]
        inv = np.linalg.inv(np.outer(a, a) + reg * np.eye(d))
        np.testing.assert_allclose(v @ inv @ a, coef[0, :, i], atol=2e-11)
        reduction = np.diag(v @ (np.eye(d) - reg * inv) @ v.T)
        np.testing.assert_allclose(gain[0, :, i], reduction, atol=2e-11)
    np.testing.assert_array_equal(j[0], np.argmax(gain[0], axis=-1))


def test_zero_and_reference_controls():
    h, q, p, w, e = s.experiment(3005, 2)
    x, y = s.truth("lag", h, q, p)
    z = s.design(np.zeros_like(x), y["long"])
    val, arr = s.risk(x, y["long"], z, w, e)
    assert val["error"] == val["all"] == val["loss"] == val["empirical"] == 0.5
    assert not np.any(arr["pred"])
    rows, arrays = s.evaluate([3005], None)
    assert len(rows) == len(s.FIXED) * len(s.LAWS) * len(s.GRIDS)
    assert all(np.isfinite(t).all() for t in arrays.values())
    assert all(r["fixed"] >= 0.25 - 1e-12 for r in rows)


def test_comparison_count_gates_and_extent():
    models = json.loads(
        (c.OUT.parent.parent / "configs/commission_a.json").read_text()
    )["models"]
    tests = list(c.cases([*s.frozen.methods(models), *s.FIXED]))
    assert len(tests) == len(set(tests)) == 7030
    assert len(tests) * len(c.PANELS) == 63270
    result = dict(
        qualified=32,
        n=32,
        wins=32,
        ties=0,
        p_holm=0.04,
        metric="long_error",
        target=0.20,
        reference=0.25,
        benefit=0.05,
        low=0.04,
        high=0.06,
    )
    assert c.direction(result) == 1
    assert c.direction(result | dict(qualified=31)) == 0
    assert c.direction(result | dict(target=0.226, benefit=0.024)) == 0
    assert (
        c.direction(
            result
            | dict(
                wins=0,
                benefit=-0.05,
                target=0.25,
                reference=0.20,
                low=-0.06,
                high=-0.04,
            )
        )
        == -1
    )
