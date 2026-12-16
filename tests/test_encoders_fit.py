import numpy as np
import pytest

import encoders as e
import motifs
from scripts import encoders_fit as f


def trial(seed=63, n=96):
    law = motifs.system(seed, "decay")
    x = e.generate(seed, motifs.ORDERS["four"], law[-1], "train", n)
    u = e.projection(seed)
    a, g = motifs.physical(law)
    v = f.vector(u, f.gn.pack(g, a, "direct"))
    h = e.dictionary(x[:, 0, :4].astype(float))
    return (
        v,
        h,
        motifs.letters(motifs.ORDERS["four"]),
        x[..., 8].astype(float),
        e.observe(x, law, u),
    )


@pytest.mark.parametrize("free", (False, True))
def test_joint_jacobian_and_alignment(free):
    v, h, order, t, y = trial(n=12)
    args = h, order, f.gn.basis(t), free
    value, jac = f.predict(v, *args)
    np.testing.assert_allclose(value, y, rtol=0, atol=1e-13)
    u, theta = f.unpack(v)
    for j, d in enumerate(np.eye(len(v)) * 1e-6):
        # In the orthogonal case the horizontal Jacobian only sees the normal-plane component.
        w, g = f.unpack(d)
        if not free:
            w = w - u @ (u.T @ w)
        up, down = (
            f.vector(u + b * w if free else f.polar(u + b * w), theta + b * g) for b in (-1, 1)
        )
        diff = (f.predict(down, *args, False) - f.predict(up, *args, False)) / (2e-6)
        np.testing.assert_allclose(diff, jac[:, j], atol=2e-8, rtol=1e-6)
    q = f.polar(np.random.default_rng(9).normal(size=(4, 4)))
    other = f.align(v, u @ q)
    np.testing.assert_allclose(f.predict(other, *args, False), y, rtol=0, atol=2e-13)
    hist = dict(theta=np.array([v, other] * 32), step=np.zeros((64, len(v))))
    np.testing.assert_allclose(f.average(v, hist, free), v, atol=1e-13)
    rng = np.random.default_rng(73)
    large = f.constrain(rng.normal(size=len(v)) * 5, free)
    u, _ = f.unpack(large)
    np.testing.assert_allclose(np.linalg.svd(u, compute_uv=False), 2 if free else 1, atol=1e-13)


@pytest.mark.parametrize("free", (False, True))
def test_joint_fit(free):
    v, h, order, t, y = trial(n=2048)
    initial = f.constrain(v + 0.003 * np.random.default_rng(47).normal(size=len(v)), free)
    before = f.predict(initial, h, order, f.gn.basis(t), free, False)
    last, trace = f.joint(initial, h, order, t, y, free)
    after = f.predict(last, h, order, f.gn.basis(t), free, False)
    assert np.linalg.norm(after - y) < 0.02 * np.linalg.norm(before - y)
    assert trace["residual"].shape == (8, 256)
    assert trace["accepted"].all()
    with pytest.raises(ValueError):
        f.joint(initial, h, order, t, y[1:], free)


def test_cross_fitting_and_ambient_moments():
    _, h, order, t, y = trial(n=2048)
    x = np.column_stack((y, h[:, 0] * 0.25))
    a = f.moments(h, t, x)
    np.testing.assert_allclose(a["mean"][0], x.T @ h / len(h), atol=1e-13)
    assert np.abs(a["residual"][:, 1]).max() < 1e-8
    np.testing.assert_allclose(a["mean"][1, 1], np.eye(14)[0] * 0.25, atol=1e-9)
    np.testing.assert_allclose(a["block_0"][1, 1, 1], 0, atol=1e-9)
    # The first fold's held-out residuals may change without changing the control fitted to the second.
    z = (t - f.weak.CENTER) / f.weak.HALF
    x[:1024, 0] += 0.5
    powers = f.weak.terms(t.shape[1])
    res, w = f.control(h, z, x, powers[powers.sum(1) <= 2])
    np.testing.assert_array_equal(a["control"][1], w[1])
    np.testing.assert_allclose(res[:1024, 0] - a["residual"][:1024, 0], 0.5, atol=1e-12)
    b = f.compress(a, order, True, 0)
    np.testing.assert_allclose(b["u"].T @ b["u"], np.eye(4), atol=1e-13)
    assert b["diagnostics"][:, 3].max() <= 0.00005**2


def test_transfer_of_fitted_features():
    from scripts import encoders_identification as study

    for name in motifs.SYSTEMS:
        task = e.Task(f"encoders_{name}_four", "measured", 9, 1, "probe", "rmse")
        bank = task.batches(63, 16)
        u = e.projection(63)
        a, g = motifs.physical(motifs.system(63, name))
        theta = f.gn.pack(g, a, "direct")
        pred = {}
        for k, (x, order, t) in study.rec.features(bank).items():
            pred[k] = f.weak.trajectory(e.dictionary(x) @ u, order, t, f.weak.powers(a)) @ g
            np.testing.assert_array_equal(pred[k].astype("f"), bank[k][1][:, -1, 0].numpy())
        for free in (True, False):
            arr, gap = study.native(u, theta, bank, pred, free)
            assert gap["double"] < 1e-10 and len(arr) == 2 * len(study.SPLITS)


def test_identification_family():
    from itertools import product
    from scripts import encoders_identification_summary as s

    data = {}
    for p, d, m, seed in product(
        s.main.PANELS, s.main.ORDERS, s.base.MODELS + s.METHODS, s.study.SEEDS
    ):
        low = m in s.METHODS
        value = 0.02 if low else 0.3
        data[p, d, m, seed] = dict(
            first=True,
            id_ok=not (m == "clean_warm" and seed == s.study.SEEDS[0]),
            id=0.1,
            probe=value,
            swap=value,
            chain=value,
            joint=value,
            outer=value,
            difference=value,
            floor=0.15,
            zero_probe=1.0,
            zero_swap=1.0,
            zero_chain=1.0,
            zero_joint=3.0,
            zero_outer=2.0,
        )
    tests, draws, more, changes = s.compute(data)
    assert (
        len(tests) + len(more) == 3520 and len(draws) == 168 * 3 * 32 and len(changes) == 160 * 32
    )
    for r in tests:
        assert r["direction"] == int(r["qualified"] == 32 and r["control"] in s.base.MODELS)
    assert all(r["direction"] == int(r["metric"] == "floor" and r["qualified"] == 32) for r in more)
