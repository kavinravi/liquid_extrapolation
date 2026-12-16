import numpy as np
import pytest

from ranktree.batch import predict
from scripts import signed_channels as ch
from scripts.bridges import signals
from signed import SYSTEMS, amplitude, response


@pytest.mark.parametrize("count", [1, 4, 16, 64])
def test_independent_sensor_changes(count):
    data = ch.sample(64, 35612, 3)
    d = ch.changed(data, count)
    a = ch.calibrate(d["raw"])
    if 1 < count < 64:
        assert not np.array_equal(d["cuts"][:, 0], d["cuts"][:, 1])
    for row in range(3):
        for channel in range(2):
            cuts = np.flatnonzero(d["cuts"][row, channel])
            assert len(cuts) == count and cuts[0] == 0
            for left, right in zip(cuts, np.r_[cuts[1:], 64], strict=True):
                x = data["ideal"][row, channel, left:right]
                y = d["raw"][row, channel, left:right]
                g, b, c = np.tanh(data["normals"][:, row, channel, left])
                np.testing.assert_allclose(
                    y,
                    np.tanh(
                        (1 + 0.3 * g) * np.arctanh(x)
                        + 1.5 * b
                        + 0.4 * c * np.sin(np.pi * x) / np.pi
                    ),
                )
                rank = (x[None, :] < x[:, None]).sum(1)
                np.testing.assert_array_equal(
                    d["known"][row, channel, left:right], (2 * rank + 1) / (right - left) - 1
                )
    za = predict(d["raw"].reshape(-1, 64), likelihood=True)
    np.testing.assert_allclose(za.reshape(3, 2, 64), a["likelihood"])
    if count == 1:
        np.testing.assert_array_equal(d["pooled"], d["known"])
    for i, (law, r, p) in enumerate(SYSTEMS.values()):
        sign = signals(data["flips"].T, r).T
        u, v = data["ideal"].transpose(1, 0, 2)
        prob = 0.5 * (1 + np.tanh(sign * amplitude(1 / 64, p) * response(law, u, v)))
        np.testing.assert_array_equal(data["sign"][i], sign)
        np.testing.assert_array_equal(data["key"][i], np.where(data["draws"][2] < prob, 1, -1))


def test_same_filter_after_sensor_recovery():
    from scripts.signed_validation import oracle
    from scripts.signed_changes import deploy

    data = ch.sample(64, 35257, 3)
    x = ch.changed(data, 4)["known"].swapaxes(1, 2)
    task = "signed_mix0"
    i = list(SYSTEMS).index(task)
    _, r, p = SYSTEMS[task]
    w = np.zeros((9, 4))
    w[0, 0] = w[2, 0] = 1.5 / np.sqrt(3)
    w[1, 1] = -w[0, 0]
    nets = {"exact": dict(power=p, rate=r, strength=1.0, weights=w.ravel())}
    key = data["key"][i]
    y = deploy(task, nets, x, key)
    expected = oracle(task, x, np.full_like(key, 1 / 64, dtype=float), key)[:, -1]
    np.testing.assert_allclose(y[:, 0], expected, atol=1e-14, rtol=0)
    np.testing.assert_allclose(y[:, 1], expected, atol=1e-14, rtol=0)
    assert (y[:, 2] == 0).all()


def test_paired_direction(monkeypatch):
    from scripts.signed_changes import conditions, contrasts, metrics

    monkeypatch.setattr(ch, "LENGTHS", (256,))
    models = (
        "truth",
        "joint",
        "scalar",
        "fast_pivot",
        "fixed",
        "pivot_linear",
        "pivot_learn",
        "pivot",
        "zero",
    )
    seeds = list(range(16))
    rows = []
    for s in seeds:
        sign = np.ones((1, 4, 256))
        data = {
            k: np.broadcast_to(np.arange(len(models), dtype=float), (1, 4, len(models)))
            for k in conditions(256)
        }
        rows.extend(metrics(data, sign, ["task"], models, 256, s, s))
    ci = list(contrasts(rows, ["task"], seeds, models))
    assert len(ci) == len(models) * 6 * 4 + (len(models) - 1 + 5) * 25
    assert all(
        row["benefit"] == 1 for row in ci if row["model"] == "truth" and row["control"] == "joint"
    )
    assert all(row["benefit"] == 0 for row in ci if row["model"] == row["control"])
