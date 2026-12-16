import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from scripts import broad_storage as bs


def direct(u, h, mat):
    r = Rotation.identity()
    for x in u:
        r = Rotation.from_rotvec(-h * (mat[:, :3] @ x + mat[:, 3])) * r
    return r.as_matrix()


def test_fractional_partition():
    v = np.array([[1.0, 0, 0], [0, 1, 0]])
    np.testing.assert_allclose(bs.sections(v, 3), [[2 / 3, 0, 0], [1 / 3, 1 / 3, 0], [0, 2 / 3, 0]])
    u = np.random.default_rng(1).normal(size=(3, 4, 8, 3))
    for k in (1, 2, 3, 13):
        part = bs.sections(u, k)
        np.testing.assert_allclose(u.sum(-2), part.sum(-2), rtol=0, atol=2e-15)
    with pytest.raises(ValueError):
        bs.encode(u[0], 0.1, 3)


def test_irregular_merge_and_local_log():
    h = 0.057
    v = h * np.random.default_rng(3).normal(size=(11, 3))
    expected = bs.integrals(v, h)
    for k in range(1, len(v)):
        a, b = bs.integrals(v[:k], h), bs.integrals(v[k:], h)
        np.testing.assert_allclose(bs.merge(a, b, k * h, (len(v) - k) * h), expected, atol=1e-15)
    np.testing.assert_allclose(
        expected[1], sum(np.cross(x, y) for i, x in enumerate(v) for y in v[:i]) / 2
    )
    np.testing.assert_allclose(expected[2], sum((i - 5) * h * x for i, x in enumerate(v)))
    batch = (v / h)[None, :, :]

    def restore(s):
        z = bs.exp(-s["mean"][0, 0] / 2)
        return z @ bs.exp(s["residual"][0, 0]) @ z

    merged = restore(bs.encode(batch[:, 3:], h, 8)) @ restore(bs.encode(batch[:, :3], h, 3))
    s = bs.encode(batch, h, 11)
    np.testing.assert_allclose(merged, restore(s), atol=1e-14)


@pytest.mark.parametrize("n", [1, 5, 29])
def test_nominal_jacobian(n):
    rng = np.random.default_rng(n)
    u = rng.normal(size=(3, n, 3))
    dt = 0.2
    x = bs.encode(u, dt, n)
    base = np.eye(3, 4)
    direction = rng.normal(size=(3, 4))
    for j, record in enumerate(u):
        nominal = direct(record, dt, base)
        np.testing.assert_allclose(bs.exp(x["rotation"][j, 0]), nominal, atol=2e-14)
        eps = 1e-6
        y = [direct(record, dt, base + s * eps * direction) for s in (1, -1)]
        derivative = bs.log(y[0] @ y[1].T) / (2 * eps)
        np.testing.assert_allclose(
            np.einsum("ijk,jk->i", x["jacobian"][j, 0], direction), derivative, atol=2e-9
        )


def test_frame_singular_reflection_and_constant_paths():
    rng = np.random.default_rng(51)
    u = rng.normal(size=(4, 24, 3))
    dt = 0.045
    s = bs.encode(u, dt, 8)
    for w in [np.eye(3), Rotation.random(random_state=rng).as_matrix()]:
        q = np.column_stack((w, np.zeros(3)))
        result = bs.decode(s, 8 * dt, q)
        for k in ("rotate", "residual", "centered"):
            np.testing.assert_allclose(
                bs.product(result[k]), [direct(r, dt, q) for r in u], atol=1e-14
            )
    for w in [np.diag([-1.0, 1, 1]), np.diag([1.0, 2, 0]), np.zeros((3, 3))]:
        q = np.column_stack((w, rng.normal(size=3)))
        decoded = bs.decode(s, 8 * dt, q)
        for i, v in enumerate(u):
            y = -dt * (v[:8] @ w.T + q[:, 3])
            area = sum(np.cross(a, b) for j, a in enumerate(y) for b in y[:j]) / 2
            np.testing.assert_allclose(bs.log(decoded["moment"][i, 0]), y.sum(0) + area, atol=2e-15)
        const = np.repeat(u[:, :1], 24, axis=1)
        ans = bs.decode(bs.encode(const, dt, 24), 24 * dt, q)
        for k in ("mean", "halves", "thirds", "thirteen", "area", "moment", "residual", "centered"):
            np.testing.assert_allclose(ans[k][:, 0], [direct(r, dt, q) for r in const], atol=1e-14)


def test_local_orders():
    panel = bs.scaling(lambda *_: None)
    for q in ("linear", "affine"):
        for k in bs.SIZE:
            values = [v["vector"] for v in panel if v["query"] == q and v["method"] == k]
            order = np.log2(values[-2] / values[-1])
            if k in ("centered", "moment") or (q == "linear" and k in ("area", "residual")):
                expected = 3
            else:
                expected = 1 if k == "nominal" else 2
            assert abs(order - expected) < 0.001
