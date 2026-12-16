from itertools import product

import numpy as np
import pytest
from scipy.linalg import expm

import motifs as m
from scripts import motifs_fit as f


def test_test_functions_and_product_integral():
    rng = np.random.default_rng(6841)
    z, w = np.polynomial.legendre.leggauss(8)
    nodes = np.array(list(product(z, repeat=3)))
    w = np.prod(list(product(w / 2, repeat=3)), axis=1)
    powers = f.terms(3)
    design = np.stack(
        [
            np.prod(np.stack([f.polynomial(nodes[:, j])[:, k] for j, k in enumerate(a)]), axis=0)
            for a in powers
        ],
        axis=1,
    )
    np.testing.assert_allclose(design.T @ (w[:, None] * design), np.eye(len(powers)), atol=2e-14)
    for i in range(3):
        slopes = rng.uniform(-0.5, 0.5, (6, 3 - i))
        t = nodes[:, i:]
        u, v = f.tests(t, slopes)
        e = np.eye(t.shape[1])[0] * 1e-5
        diff = (f.tests(t - e, slopes)[0] - f.tests(t + e, slopes)[0]) / (2e-5 * f.HALF)
        np.testing.assert_allclose(diff, v, atol=3e-10)
        ref = np.stack([design.T @ (w[:, None] * a) for a in (u, v)])
        np.testing.assert_allclose(f.integrals(powers, i, slopes), ref, atol=2e-13)


def test_control_removes_linear_signal():
    rng = np.random.default_rng(665)
    z = rng.uniform(-1, 1, (512, 3))
    x = rng.normal(size=(len(z), 4))
    y = np.stack([0.2 * x[:, 0], 0.7 * z[:, 1] * x[:, 2]], axis=1)
    result = f.moments(x, f.CENTER + f.HALF * z, y)
    assert np.linalg.norm(result["residual"]) < 1e-8
    np.testing.assert_allclose(result["mean"][1], [[0.2, 0, 0, 0], [0, 0, 0, 0]], atol=1e-9)
    # Column K is the unmodulated weight 1-z^2.
    assert result["block_1"][1, 1, 1, 2, f.K] == pytest.approx(0.7 * 2 / (3 * f.HALF), abs=1e-10)


@pytest.mark.parametrize("skew", [False, True])
def test_solver(skew):
    rng = np.random.default_rng(4)
    for rank in range(1, 5):
        x = rng.normal(size=(4, rank)) @ rng.normal(size=(rank, 9))
        a = f.project(rng.normal(size=(4, 4)), skew)
        pred, stats = f.fit_block(x, a @ x, skew)
        assert stats[3] <= 0.00025**2
        assert np.linalg.norm((pred - a) @ x) <= 0.000251
        assert np.linalg.norm(pred) <= f.RADIUS + 1e-12
        assert np.linalg.eigvalsh(pred + pred.T).max() < 1e-12
    target = rng.normal(size=(4, 4))
    np.testing.assert_allclose(
        f.fit_block(np.eye(4), target, skew)[0], f.project(target, skew), atol=0.00026
    )


@pytest.mark.parametrize("name", m.SYSTEMS)
def test_peeling_at_population_moments(name):
    rng = np.random.default_rng(105)
    coef, sensor = m.physical(m.system(57, name))
    z, w = np.polynomial.legendre.leggauss(16)
    for a in coef:
        ref = sum(
            weight * expm((f.CENTER + f.HALF * t) * a) / 2 for t, weight in zip(z, w, strict=True)
        )
        np.testing.assert_allclose(f.average(a), ref, atol=1e-14)
    path = np.eye(4)
    commands = m.letters(m.ORDERS["four"])
    data = {}
    for i, j in enumerate(commands):
        u = rng.normal(size=(4, 20))
        data[f"block_{i}"] = (path @ np.stack([u, coef[j] @ u]))[None, None]
        path = path @ f.average(coef[j])
    data["mean"] = (path @ sensor)[None, None]
    fit = f.fit(data, commands, False, 0, False)
    np.testing.assert_allclose(fit["rates"], coef, atol=5e-5)
    np.testing.assert_allclose(fit["sensor"], sensor, atol=5e-5)


def test_stable_propagation_and_maximum_time():
    rng = np.random.default_rng(914)
    x = rng.normal(size=(15, 4))
    a = rng.integers(3, size=(15, 9))
    t = rng.uniform(0.1, 4.65, size=a.shape)
    t[0] = 4.65
    g = np.stack([f.project(rng.normal(size=(4, 4)), False) for _ in range(3)])
    g[0] = np.diag([-f.RADIUS, 0, 0, 0])
    for cmd in (a, a[0]):
        z = f.trajectory(x, cmd, f.basis(t), f.powers(g))
        for j, row in enumerate(np.broadcast_to(cmd, t.shape)):
            truth = x[j]
            for k, u in zip(row, t[j], strict=True):
                truth = truth @ expm(u * g[k])
            np.testing.assert_allclose(z[j], truth, atol=2e-13)


def test_gap_bound_on_almost_singular_data():
    rng = np.random.default_rng(314)
    for skew in (True, False):
        for eps in (1.0, 1e-3, 1e-7, 0):
            x = np.diag([1, 0.3, eps, 0])
            z = rng.normal(size=(4, 4))
            matrix, info = f.fit_block(x, z, skew)
            assert info[3] <= 2.51e-9
            # A second feasible solve cannot gain more than the first certificate.
            other, _ = f.fit_block(x, z, skew, tol=0.000002)
            assert (
                np.linalg.norm(matrix @ x - z) ** 2 - np.linalg.norm(other @ x - z) ** 2
                <= info[3] + 2e-13
            )


def test_fitted_sensor_and_evaluation():
    from scripts import motifs_recovery as recovery
    from harness.tasks import get_task

    class Capture:
        def save(self, name, **arrays):
            self.data = arrays

    with m.installed():
        bank = get_task("motifs_lossy_four").batches(64, 32, 256)
    x, y = [v.double().numpy() for v in bank["train"]]
    true = m.physical(m.system(64, "lossy"))
    match = dict(
        rates=true[0], sensor=true[1], prefix=np.eye(4)[None], diagnostics=np.zeros((12, 5))
    )
    train = x[:, 0, :4], x[0, :, 4:7].argmax(-1), f.basis(x[..., 8]), y[:, -1, 0]
    arch = Capture()
    info, calib, paths, sensors = recovery.forecast(
        arch, "check", match, train, recovery.features(bank), {}
    )
    target = {k: b[:, -1, 0].double().numpy() for k, (_, b) in bank.items() if k != "train"}
    rows = list(recovery.score(info, target, calib, train[-1], paths, sensors, match, true))
    assert all(u["id_ok"] and u["probe"] < 1e-6 and u["chain"] < 1e-6 for u in rows)
    np.testing.assert_allclose(arch.data["refit"], true[1], atol=1e-7)


def test_population_gram_and_probe_radii():
    from scripts.motifs_geometry import second_moment, radius

    rng = np.random.default_rng(38)
    nodes, w = np.polynomial.legendre.leggauss(12)
    for name in ("plus", "lossy"):
        law = m.system(196, name)
        for a in m.physical(law)[0]:
            v = rng.normal(size=4)
            exact = second_moment(a) @ np.outer(v, v).ravel()
            paths = np.stack([expm((f.CENTER + f.HALF * t) * a) @ v for t in nodes])
            np.testing.assert_allclose(
                exact, (paths.T @ (w[:, None] * paths) / 2).ravel(), atol=1e-13
            )
        g = law[1]
        width = len(law[-1])
        indices = np.indices([len(w)] * width).reshape(width, -1).T
        t = 1.275 + 0.275 * nodes[indices]
        weights = np.prod(w[indices] / 2, axis=1)
        command = m.letters(law[-1])
        other = g.copy()
        other[2] *= -1 if name == "plus" else 0

        def sensor(gen):
            block = m.transitions(gen, command, t)
            y = np.broadcast_to(np.eye(4)[0], (len(t), 4))
            for rep in block.transpose(1, 0, 2, 3)[::-1]:
                y = np.einsum("nij,nj->ni", rep, y)
            return y

        actual = np.sqrt(weights @ np.sum((sensor(g) - sensor(other)) ** 2, axis=1)) / 2
        worst, pair = radius(name, "two", g)
        assert worst > pair
        assert pair == pytest.approx(actual, abs=2e-13)


def test_recovery_interactions_and_floors():
    from scripts import motifs_recovery_summary as r

    data = {}
    for p, d, method, s in product(r.main.PANELS, r.ORDERS, r.ALL, r.SEEDS):
        x = {"sign": (0.8, 0.01, 0.01), "damping": (0.26, 0.26, 0.01), "dense": (0.1, 0.1, 0.1)}[p][
            list(r.ORDERS).index(d)
        ]
        data[p, d, method, s] = dict(
            probe=x,
            swap=0.25,
            chain=0.25,
            id=0.05,
            floor=0.2,
            difference=0.25,
            zero_probe=1.0,
            zero_swap=1.0,
            zero_chain=1.0,
            first=True,
            id_ok=not (method == "fixed" and s == 57119 and d == "two" and p == "sign"),
        )
    tests, draws, more, raw = r.compute(data)
    assert len(tests + more) == 2264 and len(draws) == 144 * 3 * 32 and len(raw) == 248 * 32
    assert sum(t["qualified"] < 32 for t in more) == 3
    for t in more:
        assert t["direction"] == int(t["qualified"] == 32)
        if t["metric"] == "interaction":
            assert t["benefit"] == pytest.approx(1.04)
        if t["metric"] == "floor":
            assert t["benefit"] == pytest.approx(0.19)
