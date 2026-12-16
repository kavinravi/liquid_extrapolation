"""Independent binary64 gyroscope products and analytic calibration from one projection."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from harness.storage import require

BASE = np.eye(3, 4).ravel()
METHODS = ("ls", "ls_zero", "ls_fixed", "ls_learned")


def corrections(r, gamma):
    out = r.copy()
    out[:, 1:] += gamma * np.cross(r[:, 1:], r[:, :-1])
    return out


def apply(v, r):
    """Multiply in chronological order, with body rotations acting on the left."""
    rot = Rotation.from_rotvec(r.reshape(-1, 3)).as_matrix().reshape(*r.shape, 3)
    path = []
    for m in rot.swapaxes(0, 1):
        v = np.einsum("nij,nj->ni", m, v)
        path.append(v)
    return rot, np.stack(path, 1)


def unpack(x, par, gamma):
    mat = par[:12].reshape(3, 4)
    r = -x[..., 7:] * (x[..., 3:6] @ mat[:, :3].T + mat[:, 3])
    return r, corrections(r, par[12] if len(par) == 13 else gamma)


def transpose_left(z, v):
    t = np.linalg.norm(z, axis=-1, keepdims=True)
    small = t < 1e-3
    d = np.where(small, 1.0, t)
    b = 0.5 * np.sinc(t / (2 * np.pi)) ** 2
    c = np.where(small, 1 / 6 - t**2 / 120 + t**4 / 5040, (t - np.sin(t)) / d**3)
    w = np.cross(z, v)
    return v - b * w + c * np.cross(z, w)


def derivative(x, par, gamma=0.0):
    if len(par) == 13:
        gamma = par[12]
    r, z = unpack(x, par, gamma)
    rot, path = apply(x[:, 0, :3], z)
    p = np.zeros_like(path)
    p[:, -1, 0] = 1
    for i in range(x.shape[1] - 1, 0, -1):
        p[:, i - 1] = np.einsum("nji,nj->ni", rot[:, i], p[:, i])
    g = transpose_left(z, np.cross(path, p))
    j = g.copy()
    j[:, 1:] += gamma * np.cross(r[:, :-1], g[:, 1:])
    j[:, :-1] += gamma * np.cross(g[:, 1:], r[:, 1:])
    u = np.concatenate((x[..., 3:6], np.ones_like(x[..., 7:])), axis=-1)
    jac = np.einsum("nti,ntj->nij", j, -x[..., 7:] * u).reshape(len(x), 12)
    if len(par) == 13:
        a = np.sum(g[:, 1:] * np.cross(r[:, 1:], r[:, :-1]), axis=(1, 2))
        jac = np.column_stack((jac, a))
    return path[:, -1, 0], jac


def fit(x, y, method):
    require(method in METHODS and x.shape[1:] == (16, 8) and y.shape == (len(x),), "Training data")
    x = x.astype(float)
    initial = np.zeros(12) if method == "ls_zero" else BASE.copy()
    if method == "ls_learned":
        initial = np.r_[initial, 0.0]
    gamma = 1 / 12 if method == "ls_fixed" else 0
    params, residuals, derivatives = [], [], []

    def fun(p):
        answer, jac = derivative(x, p, gamma)
        params.append(p.copy())
        residuals.append(answer - y)
        derivatives.append(jac)
        return residuals[-1]

    def grad(p):
        np.testing.assert_array_equal(p, params[-1])
        return derivatives[-1]

    fit = least_squares(
        fun, initial, jac=grad, method="trf", max_nfev=200, ftol=1e-12, xtol=1e-12, gtol=1e-12
    )
    require(fit.nfev == len(params), "Unexpected number of evaluations")
    sv = np.linalg.svd(fit.jac, compute_uv=False)
    return dict(
        par=fit.x,
        singular=sv,
        parameters=np.stack(params),
        residuals=np.stack(residuals),
        derivatives=np.stack(derivatives),
        status=fit.status,
        evaluations=fit.nfev,
        optimality=fit.optimality,
        rmse=np.sqrt(np.mean(fit.fun**2)),
    )


def orientations(x, raw, dt, fitted):
    x = x.astype(float)
    first = x[:, 0, :3]
    out = {"stay": first}
    for method in ("unit", *METHODS):
        par = BASE if method == "unit" else fitted[method]["par"]
        r, z = unpack(x, par, 1 / 12 if method == "ls_fixed" else 0.0)
        out[method] = apply(first, z)[1][:, -1]
        if method in ("unit", "ls"):
            out[method + "_reverse"] = apply(first, r[:, ::-1])[1][:, -1]
            out[method + "_mean"] = apply(first, r.sum(1, keepdims=True))[1][:, -1]
            mat = par[:12].reshape(3, 4)
            high = -dt * (raw @ mat[:, :3].T + mat[:, 3])
            out[method + "_full"] = apply(first, high)[1][:, -1]
        if method == "unit":
            out["unit_fixed"] = apply(first, corrections(r, 1 / 12))[1][:, -1]
    for v in out.values():
        np.testing.assert_allclose(
            np.linalg.norm(v, axis=1), np.linalg.norm(first, axis=1), rtol=0.0, atol=1e-12
        )
    return out
