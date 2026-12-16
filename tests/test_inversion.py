"""Fresh observation histories, causal midpoint, and independent risk integration."""

from collections import Counter
import numpy as np
import pytest
import torch

from harness import build_model
from scripts import inversion_transfer as s, inversion_contrasts as c
from scripts.horizon_scores import score


@pytest.mark.parametrize("task", s.TASK_NAMES)
def test_same_previous_measurements_and_known_order(task):
    data = s.cases(task, 902421, 11)
    u = data["ordinary"]["history"][..., 1]
    for v, n in (("ordinary", 0), ("last", 1), ("long", 8)):
        a = data[v]
        q = a["query"]
        y = a["truth"]
        h = a["history"]
        np.testing.assert_array_equal(h[..., 1], u)
        np.testing.assert_array_equal(
            q[..., 0], np.broadcast_to(q[0, :, 0, 0][None, :, None], q.shape[:-1])
        )
        np.testing.assert_array_equal(
            q[..., 1], np.broadcast_to([-0.5, 0.5], q.shape[:-1])
        )
        np.testing.assert_array_equal(q[..., -1], data["ordinary"]["query"][..., -1])
        assert (y[..., 1] > y[..., 0]).all()
        assert np.all((h[..., -1] > 0.5) == (np.arange(8) >= 8 - n))
        if task.endswith("difference"):
            k = np.random.default_rng([89502, 902421]).uniform(2, 4)
            r = k * q[..., 0, -1]
            np.testing.assert_allclose(
                y[..., 1] - y[..., 0], np.exp(-r) * r * r / 2, rtol=0, atol=1e-7
            )
    np.testing.assert_array_equal(
        data["last"]["history"][:, :7], data["ordinary"]["history"][:, :7]
    )


def test_probability_by_interval_algebra_agrees_with_partition():
    rng = np.random.default_rng(2841)
    for n in range(16):
        y = np.sort(rng.normal(size=(2, 128, 2)), axis=-1)
        p = rng.normal(size=y.shape)
        if n % 3 == 0:
            p[:, :40, 0] = p[:, :40, 1]
        result = s.losses(p, y)
        for name, q in (("", p), ("sorted_", np.sort(p, axis=-1))):
            z = score(q, y)
            for k in ("average", "either"):
                assert result[name + k] == pytest.approx(z[k], abs=1e-14)
            assert result["mass"] == pytest.approx(z["mass"], abs=1e-14)


@torch.inference_mode()
def test_forecasts_from_independent_single_inputs():
    task = s.TASK_NAMES[14]
    torch.manual_seed(21016)
    inputs = s.cases(task, 912071, 39)
    with s.installed():
        net = build_model(task, "liquid", 32).double().eval()
        data = dict((m["view"], d) for m, d in s.evaluate(net, inputs))
        for v in s.VIEWS:
            a = inputs[v if v != "split" else "long"]
            seq = a["history"][36].copy()
            if v == "split":
                seq[-1, -1] /= 2
                mid = net(torch.from_numpy(seq[None]))[0, -1, 0].item()
                assert data[v]["midpoint"][36] == pytest.approx(mid, abs=1e-12)
                seq = np.vstack((seq, seq[-1]))
                seq[-1, 0] = mid
            for i in (0, 1):
                for j in (0, 1):
                    x = np.vstack([seq, a["query"][i, 36, j]])
                    val = net(torch.from_numpy(x[None]))[0, -1, 0].item()
                    assert data[v]["pred"][i, 36, j] == pytest.approx(val, abs=1e-12)


def test_panel_interactions_and_cutoffs():
    rows = list(c.panel())
    assert len(set(rows)) == len(rows) == 5320
    assert Counter(q[0] for q in rows) == dict(
        models=504,
        reading=32,
        interaction=32,
        history=1728,
        query=576,
        threshold=144,
        floor=2304,
    )
    assert [(x.split("_")[-1], y.split("_")[-1]) for x, y in c.PAIRS] == [
        ("keep100", "reset100"),
        ("keep100", "reset100"),
        ("second", "reset"),
        ("second", "first"),
    ]
    q = next(r for r in rows if r[0] == "interaction")
    data = {}
    for seed in c.SEEDS:
        for t, p in ((q[1], 0.45), (q[5], 0.20)):
            data[t, q[2], seed, "long"] = dict(short_inverted=p, passed=1)
            data[t, q[2], seed, "ordinary"] = dict(short_inverted=0.1, passed=1)
    r = c.contrast(data, *q)
    assert r["benefit"] == pytest.approx(-0.25)
    assert c.direction(r | dict(p_holm=0.001)) == -1
