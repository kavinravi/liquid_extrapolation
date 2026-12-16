import os

import numpy as np
import pytest
import torch
from scipy.integrate import solve_ivp
from scipy.spatial.transform import Rotation

import attitude as a
from attitude.models import KINDS, Motion, Sequence, rotate
from harness import TASKS
from harness.tasks import validate_bank


def test_validity_includes_interior_and_both_endpoints():
    motion = np.r_[False, np.ones(10, bool), False, np.ones(6, bool)]
    valid = np.ones_like(motion)
    valid[[3, 7, 15]] = False
    idx, ok = a.windows(motion, valid, 3)
    assert idx.tolist() == [1, 4, 7, 12] and not ok.any()
    valid[[7, 15]] = True
    np.testing.assert_array_equal(a.windows(motion, valid, 3)[1], [False, True, True, True])
    assert not a.windows(~valid & False, valid, 3)[0].size


def test_rotation_and_grouping():
    rng = np.random.default_rng(53)
    h = rng.normal(size=(32, 3))
    v = rng.normal(size=h.shape)
    v[0] = 0
    r = torch.tensor(v, requires_grad=True)
    y = rotate(torch.tensor(h), r)
    np.testing.assert_allclose(y.detach(), Rotation.from_rotvec(v).apply(h), atol=2e-15)
    y.sum().backward()
    assert r.grad.isfinite().all()
    torch.testing.assert_close(r.grad[0], torch.tensor(np.cross(h[0], np.ones(3))))


def test_body_rotation_and_markers(monkeypatch):
    # Construct optical attitudes in world coordinates with a nontrivial start pose.
    n = 257
    v = np.broadcast_to([0, 1, 0], (n, 3)).astype(np.float32)
    start = Rotation.from_rotvec([0.2, -0.4, 1.3])
    z = np.linspace(0, np.pi / 2, n)
    q = (start * Rotation.from_euler("z", z)).as_quat()[:, [3, 0, 1, 2]]
    g = np.zeros((n, 3))
    g[:, 2] = z[-1] / ((n - 1) * a.PERIOD)
    monkeypatch.setattr(a, "recording", lambda _: (np.ones(n, bool), q, g, v))
    with a.installed():
        task = TASKS["attitude_dev"]
        for k in ("id", "coarse", "repeat", "fine"):
            start, x, y = a.render(101, k)
            assert start.tolist() == [0]
            assert y[0, -1, 0] == 1 and not y[0, :-1].any()
            assert not x[:, 1:, :3].any()
            assert x[..., 6].sum() == 1
            torch.testing.assert_close(Motion(task, 36, "rigid")(torch.tensor(x)), torch.tensor(y))


def test_cross_product_order():
    h = np.array([0.6, 0.3, 0.4])
    w = np.array([1.0, 0, 0])
    d = np.array([0, 1, 0])
    with a.installed():
        task = TASKS["attitude_dev"]
        rigid, fixed = [Motion(task, 36, k).double() for k in ("rigid", "fixed")]
    for t in (0.4, 0.2, 0.1):
        u = np.zeros((1, 2, 8))
        u[0, :, 3:6] = [w - t * d, w]
        u[..., 7] = t
        true = solve_ivp(
            lambda s, v: np.cross(-w - (s - t / 2) * d, v),
            (0, t),
            h,
            method="DOP853",
            atol=1e-13,
            rtol=1e-13,
        )
        assert true.success

        def err(model):
            v = model.step(torch.tensor(h), model.increments(torch.tensor(u))[0, 1])
            return np.linalg.norm(v.detach().numpy() - true.y[:, -1])

        assert err(fixed) < 0.03 * err(rigid)


def test_held_input_invariant_and_subdivision():
    with a.installed():
        m = Motion(TASKS["attitude_dev"], 36, "both").double()
    with torch.no_grad():
        m.extra["decay"].copy_(torch.tensor([0.25, 0.11]))
        m.extra["phase"].copy_(torch.tensor([-0.27, 0.33]))
    rng = np.random.default_rng(68)
    h, r = torch.tensor(rng.normal(size=(2, 32, 3)))
    u = m.step(h, r)
    torch.testing.assert_close(u, m.step(m.step(h, r * 0.25), r * 0.75))
    torch.testing.assert_close((u * r).sum(-1), (h * r).sum(-1))
    assert (u.norm(dim=-1) <= h.norm(dim=-1) + 1e-12).all()


def test_no_marker_channel_or_future_leak_and_finite_backward():
    torch.manual_seed(1729)
    with a.installed():
        task = TASKS["attitude_dev"]
        x = torch.randn(4, 8, 8)
        x[..., 7] = 0.056
        x[..., 6] = 0
        x[:, 0, 3:6] = 0
        x[:, -1, 6] = 1
        modified = x.clone()
        modified[..., 6] = 1
        modified[:, 4:, 3:6] += 2
        for k in (*KINDS, "liquid", "standalone", "axis"):
            m = (Motion if k in KINDS else Sequence)(task, 12, k)
            torch.testing.assert_close(m.path(x)[:, :4], m.path(modified)[:, :4])
            out = m(x)
            assert not out[:, :-1].any()
            out.sum().backward()
            assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters())
        y = {"k": np.zeros((3, 16, 1))}
        p = {"k": y["k"].copy()}
        p["k"][:, -1] = 2
        assert a.summarize(p, y)["k"]["rmse"] == 2
        p["k"][:, 2] = 1
        with pytest.raises(ValueError):
            a.summarize(p, y)


@pytest.mark.skipif("BROAD_DIR" not in os.environ, reason="BROAD rotations not configured")
def test_development_records():
    with a.installed():
        task = TASKS["attitude_dev"]
        bank = task.batches(48000, 2048, 260)
        validate_bank(task, bank)
        other = task.batches(48003, 2048, 260)
    assert {k: len(x) for k, (x, y) in bank.items()} == dict(
        train=260, id=126, short=504, longer=31, coarse=126, fine=126, repeat=126
    )
    assert a.samples(1, 256)[1].sum() == 130
    x, y = bank["train"]
    assert torch.equal(x[:130, 0, 0].sort().values, x[130:, 0, 0].sort().values)
    assert not torch.equal(x, other["train"][0])
    for k in a.SCHEMES:
        for b, c in zip(bank[k], other[k], strict=True):
            assert torch.equal(b, c)
    for k in ("coarse", "repeat", "fine"):
        assert torch.equal(bank[k][1][:, -1], bank["id"][1][:, -1])
        assert torch.equal(bank[k][0][:, 0, :3], bank["id"][0][:, 0, :3])
    assert torch.equal(bank["id"][0][..., 3:6].repeat_interleave(4, 1), bank["repeat"][0][..., 3:6])
    omega = bank["fine"][0][..., 3:6].reshape(126, 16, 4, 3).mean(2)
    torch.testing.assert_close(omega, bank["id"][0][..., 3:6], atol=1e-6, rtol=1e-6)
    assert set(a.TRIALS["attitude_dev"]["slow"]).isdisjoint(a.TRIALS["attitude_eval"]["fast"])
