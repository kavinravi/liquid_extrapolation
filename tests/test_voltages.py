import os

import numpy as np
import pytest
import torch

from contexts import Prompt, META
from harness import TASKS
from harness.tasks import validate_bank
from voltages import encode, examples, windows, training, scores, installed, records
from voltages.record import split, decode, templates


def test_archive_and_device_boundaries():
    with pytest.raises(ValueError, match="Wrong pulse"):
        list(decode(b"incomplete"))
    cells = [f"{g}_{i}" for g, n in zip("ABCD", [16, 8, 21, 30]) for i in range(n)]
    groups = split(cells)
    assert groups == split(cells[::-1])
    assert list(map(len, groups)) == [39, 12, 24]
    assert sorted(sum(groups, [])) == sorted(cells)
    with pytest.raises(ValueError):
        split(cells[:-1])
    code = np.array([0, 1, 1])
    learn = np.array([True, True, False])
    current = np.array([[0.5, 1, 0, 0.5], [0, -1, 1, 0], [0, 1, -1, -1.0]])
    original = templates(current, code, learn)
    current[2] *= -100
    np.testing.assert_equal(templates(current, code, learn), original)
    np.testing.assert_equal(original, [[0, 1, 0, 0.5], [0, -1, 1, 0]])


def test_windows_and_no_future_sensor_access():
    u = np.tile(np.r_[0, np.repeat(np.arange(30) % 2, 4)], (8, 1))
    cuts = windows(u[0], False)
    np.testing.assert_equal(cuts[:, 0], [24, 48, 72, 96])
    np.testing.assert_equal(cuts, windows(u[0], True))
    v = np.tile(3.5 + np.arange(121) / 1000, (4, 1))
    c = np.arange(4)
    x, y = encode(u, v, c, cuts)
    hist = x[:, 0, :META].reshape(4, 12, 4)
    np.testing.assert_allclose(hist[0, :, 2], np.arange(-11, 1) * 0.01, atol=1e-7)
    np.testing.assert_allclose(y[0, :, 0], [0.04, 0.08, 0.12, 0.16], atol=1e-7)
    assert not x[:, 1:, :META].any()
    for row, t in zip(v, cuts[:, 0]):
        row[t + 1 :] += 10
    xx, yy = encode(u, v, c, cuts)
    assert torch.equal(x, xx) and not torch.equal(y, yy)
    data = c, c, v
    s, z = training(u, data, 1, 256)
    assert set((s[..., -1] * 8).flatten().tolist()) == {1, 2, 3}
    assert (s[..., -1].view(256, 4, 2).sum(-1) == 0.5).all()
    torch.testing.assert_close((s, z), training(u, data, 1, 256))
    with pytest.raises(ValueError, match="full evaluation"):
        examples(u, data, "coarse", limit=5)
    with pytest.raises(ValueError, match="Crossed pulse"):
        examples(u, data, "novel")
    with installed():
        task = TASKS["pulse_transfer"]
        for blind in (False, True):
            m = Prompt(task, 8, spec="liquid", blind=blind).eval()
            x1 = x.clone()
            x1[:, 0, 2] += 4
            assert torch.equal(m(x), m(x1)) == blind
            x2 = x.clone()
            x2[:, 2:, -3] += 1
            torch.testing.assert_close(m(x)[:, :2], m(x2)[:, :2])


def test_endpoints_have_equal_cell_weight():
    v = np.zeros((4, 8, 1))
    p = np.zeros_like(v)
    p[:, ::2] = 99
    p[-1, 1::2] = 2
    s = scores(p, v, np.array([0, 0, 0, 1]))
    assert s["rmse"] == 100 and s["pooled"] == 100
    assert s["cell00"] == 0 and s["cell01"] == 200
    assert scores(p[:3], v[:3], np.array([0, 0, 1]))["rmse"] == 0
    s = scores(p[1:], v[1:], np.array([0, 0, 1]))
    assert s["rmse"] == 100 and s["pooled"] == pytest.approx(200 / np.sqrt(3))


@pytest.mark.skipif(
    not os.environ.get("PULSE_FILE"), reason="Original archive slice absent"
)
def test_real_windows_unchanged_endpoints():
    command, groups = records()
    for i, u in enumerate(command):
        times = windows(u, i >= 4)
        for w in times:
            for a, b in zip(w, w[1:]):
                assert np.all(u[a + 1 : b + 1] == u[b])
    assert len(groups["train"][0]) == 5032
    with installed():
        t = TASKS["pulse_transfer"]
        data = t.batches(7, 10380, 4)
        validate_bank(t, data)
        assert set(TASKS["pulse_cal"].batches(7, 10380)) == {"id"}
        for a, b, n in (("ordinary", "coarse", 10380), ("divided", "novel", 10048)):
            x, y = data[a]
            z, w = data[b]
            assert len(x) == n and torch.equal(y[:, 1::2], w)
            assert torch.equal(x[:, 0, :META], z[:, 0, :META])
            assert torch.equal(x[:, :, -1].view(n, 4, 2).sum(-1), z[:, :, -1])
            assert torch.equal(
                x[:, :, META : META + 2],
                z[:, :, META : META + 2].repeat_interleave(2, 1),
            )


@pytest.mark.parametrize("arm", ["mlp", "swiglu", "liquid"])
@pytest.mark.parametrize("rule", ["fixed", "learned", "moving"])
def test_response_head_readings_and_subdivision(arm, rule):
    from voltages.response import Response

    u = np.tile(np.r_[0, np.repeat(np.arange(30) % 2, 4)], (8, 1))
    cuts = windows(u[0], False)
    v = np.tile(3.5 + np.arange(121) / 1000, (4, 1))
    coarse, _ = encode(u, v, np.arange(4), cuts)
    fine, _ = encode(u, v, np.arange(4), cuts, divide=True)
    with installed():
        task = TASKS["pulse_transfer"]
        if arm == "mlp" and rule == "moving":
            with pytest.raises(ValueError):
                Response(task, 8, spec=arm, rule=rule)
            return
        for blind in (True, False):
            m = Response(task, 8, spec=arm, rule=rule, blind=blind)
            p = m(coarse)
            if rule != "moving":
                torch.testing.assert_close(p, m(fine)[:, 1::2], rtol=2e-6, atol=5e-7)
            edited = coarse.clone()
            edited[:, 0, 2:META:4] += 4
            assert torch.equal(p, m(edited)) == blind
            changed = coarse.clone()
            changed[:, 2:, -3:] *= 0.5
            torch.testing.assert_close(p[:, :2], m(changed)[:, :2])
            p.sum().backward()
            assert all(
                w.grad is not None and torch.isfinite(w.grad).all()
                for w in m.parameters()
            )
