import json

import numpy as np
import pytest
import torch

from basisfit import Basis
from commission import installed
from dwell import Interval
from harness import TASKS
from scripts import arrival_transfer as s, arrival_contrasts as c, frozen


@pytest.mark.parametrize("shape", s.SHAPES)
def test_matched_medians_and_onset(shape):
    for onset in s.ONSET:
        h = 0.5 if onset == "fast" else 1
        vals = s.cumulative(shape, onset, np.array([0, 1e-6, h, 2]))
        assert vals[0] == 0 and vals[2] == 0.5 and 0.5 < vals[3] <= 1
        assert (vals[1] < 1e-10) == (onset == "delayed")


def test_exact_endpoint_law_switch_and_subdivision():
    h, q, t, o, e = s.experiment(624, 8)
    np.testing.assert_array_equal(o[:, 0] + o[:, 1], 1)
    np.testing.assert_array_equal(q[:, 0, ..., :2], q[:, 1, ..., :2])
    np.testing.assert_allclose(
        q[:, 1, ..., 2], 0.56 + 0.08 * (q[:, 0, ..., 2] - 0.175) / 0.15
    )
    split = np.repeat(h, 2, axis=1)
    split[..., 2] /= 2
    y = s.responses(h, t, o)
    np.testing.assert_allclose(
        s.responses(split, t, o)[..., 1::2], y, atol=5e-14, rtol=0
    )
    np.testing.assert_allclose(s.responses(h, t, 1 - o), y[:, :, ::-1])
    assert np.abs(y).max() <= 1
    # The immediate exponential has an independent one-state realization.
    for k, sign in enumerate([1, -1]):
        states = np.zeros(o.shape)
        out = []
        for u, m, dt in h.transpose(1, 2, 0):
            d = dt[:, None, None] * (0.5 + np.abs(m[:, None, None] - o)) / t[:, None]
            states += (1 - np.exp2(-d)) * (u[:, None, None] - states)
            out.append((states[..., 0] + sign * states[..., 1]) / 2)
        np.testing.assert_allclose(y[2 + k, :, :, 0], np.stack(out, -1), atol=1e-14)
    np.testing.assert_allclose(
        s.devices(624, 8)["readings"], y[..., 0, :] + e[:, None, :]
    )


@pytest.mark.parametrize("tag", ["swiglu", "liquid", "lag"])
@torch.inference_mode()
def test_all_orders_match_network_directly(tag):
    torch.manual_seed(774)
    with installed():
        task = TASKS["commission_test"]
        net = (
            (
                Interval(task, 12, cell="lag", both=True)
                if tag == "lag"
                else Basis(task, 12, spec=tag)
            )
            .double()
            .eval()
        )
    rows, arrays = s.evaluate([701], net, 2)
    assert len(rows) == 36
    a = s.devices(701, 2)
    for j, i, t in [(0, 1, 0), (15, 0, 1), (17, 1, 1)]:
        queries = a["query"][i].reshape(-1, 3, 3)
        path = np.zeros((12, 3, 51))
        path[:, :, -3:] = queries
        u, m, d = a["history"][i].T
        path[:, 0, :48] = np.stack((u, m, a["readings"][j, i, t], d), -1).ravel()
        expected = net(torch.from_numpy(path)).numpy().reshape(2, 6, 3)
        np.testing.assert_allclose(
            expected, arrays["701_net_predictions"][j, i, t], atol=1e-11, rtol=0
        )


def test_score_oracles_and_span_ties():
    y = s.devices(759, 20)["truth"][7, :, :, 1].copy()
    y[:2] = 0
    rng = np.random.default_rng(743)
    p = np.repeat(rng.normal(size=y[:, :1].shape), 2, axis=1)
    r = s.score(p, y)
    assert r["peak"] >= r["peak_blind"] > 0 and r["regret"] >= r["blind"] > 0
    assert r["tied"] >= 0.1
    assert s.score(y, y)["peak"] == s.score(y, y)["regret"] == 0
    assert s.score(7 * p, 7 * y)["peak"] == pytest.approx(r["peak"])


def test_registered_contrasts_and_interactions():
    models = frozen.methods(
        json.loads((c.OUT.parent.parent / "configs/commission_a.json").read_text())[
            "models"
        ]
    ) + list(s.FIXED)
    assert len(set(c.cases(models))) == 690
    assert (
        len(c.PANELS) == 24
        and 24 * 690 + 4 * len(c.REFS) * (2 * len(models) + 2 * (len(models) - 1))
        == 18168
    )
    u = {
        c.BASE: dict(delta_regret=0.08),
        c.GRAFT: dict(delta_regret=0.03, longer_regret=0.06, longer_blind=0.12),
    }
    v = {
        c.BASE: dict(delta_regret=0.04),
        c.GRAFT: dict(delta_regret=0.02, longer_regret=0.12, longer_blind=0.08),
    }
    for k, w in [("delta_regret", 0.03), ("excess_regret", 0.1)]:
        a, b = c.interaction(u, v, c.GRAFT, k)
        assert b - a == pytest.approx(w)
        r = c.result(
            ("p",), ("q",), c.GRAFT, c.BASE, k, k, np.full(32, a), np.full(32, b), 32
        )
        assert c.classify(r | dict(p_holm=1e-5)) == 1
        assert c.classify(r | dict(p_holm=1e-5, qualified=31)) == 0
    fake = dict(
        metric="longer_peak",
        benefit=0.0045,
        reference=0.01,
        target=0.0055,
        n=32,
        qualified=32,
        wins=32,
        low=0.004,
        high=0.005,
        p_holm=1e-6,
        panel="q",
        comparison_panel="q",
    )
    assert c.classify(fake) == 0
    assert c.classify(fake | dict(benefit=0.006)) == 1
