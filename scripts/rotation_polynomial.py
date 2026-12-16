"""Polynomial rates determined from subinterval means or Legendre moments."""

from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss, legint, legval, legvander
from scipy.integrate import solve_ivp

from scripts import broad_storage as bs

SIZE = dict(
    four=12, line=6, line_bins=6, quad=9, quad_bins=9, cubic=12, line_anchor=9, quad_anchor=12
)


@lru_cache(maxsize=24)
def averages(width, degree):
    """Average of each shifted basis polynomial over each elementary interval."""
    edges = np.linspace(-1, 1, width + 1)
    integrals = legval(edges, legint(np.eye(degree + 1)))
    return np.diff(integrals, axis=-1).T * (width / 2)


def projection(blocks, degree):
    width = blocks.shape[-2]
    weights = averages(width, degree).T * ((2 * np.arange(degree + 1) + 1)[:, None] / width)
    return weights @ blocks


def from_bins(y, h):
    count = y.shape[-2]
    return np.linalg.inv(averages(count, count - 1)) @ (y * (count / h))


@lru_cache(maxsize=12)
def stencil(degree, refinement):
    a = 1 / (2 - 2**0.2)
    nodes = 0.5 + np.array([-1.0, 1.0]) * np.sqrt(3) / 6
    weight = 0.25 + np.array([1.0, -1.0]) * np.sqrt(3) / 6
    start = 0.0
    rows = []
    for _ in range(2 * refinement):
        for length in (a, 1 - 2 * a, a):
            d = length / (2 * refinement)
            basis = legvander(2 * (start + d * nodes) - 1, degree)
            rows.append(d * np.stack([weight, weight[::-1]]) @ basis)
            start += d
    return np.vstack(rows)


def halves(coeff, h, mat, refinement=1):
    w, b = mat[:, :3], mat[:, 3]
    basis = stencil(coeff.shape[-2] - 1, refinement)
    r = -h * (basis @ (coeff @ w.T) + basis[:, :1] * b)
    steps = bs.exp(r)
    j = len(basis) // 2
    return bs.product(steps[..., :j, :, :]), bs.product(steps[..., j:, :, :])


def adjustment(coeff, h, rotation, refinement):
    left, right = halves(coeff, h, np.eye(3, 4), refinement)
    return bs.log(right.swapaxes(-1, -2) @ bs.exp(rotation) @ left.swapaxes(-1, -2))


def encode(u, dt, width, base, refinement=1):
    h = dt * width
    blocks = u.reshape(len(u), -1, width, 3)
    coeff = projection(blocks, 3)
    result = dict(
        four=bs.sections(dt * blocks, 4),
        cubic=coeff,
        line_bins=from_bins(base["halves"], h),
        quad_bins=from_bins(base["thirds"], h),
    )
    for name, n in (("line", 2), ("quad", 3)):
        result[name + "_anchor"] = adjustment(coeff[..., :n, :], h, base["rotation"], refinement)
    return result


def decode(s, h, mat, refinement=1):
    w, b = mat[:, :3], mat[:, 3]
    cof = np.cross(w[:, [1, 2, 0]], w[:, [2, 0, 1]], axis=0)
    result = dict(four=bs.product(bs.exp(-s["four"] @ w.T - h * b / 4)))
    for name in ("line_bins", "quad_bins", "cubic", "line", "quad"):
        if name in ("line", "quad"):
            coeff = s["cubic"][..., : 2 if name == "line" else 3, :]
        else:
            coeff = s[name]
        left, right = halves(coeff, h, mat, refinement)
        result[name] = right @ left
        if name in ("line", "quad"):
            adjusted = s[name + "_anchor"] @ cof.T
            result[name + "_anchor"] = right @ bs.exp(adjusted) @ left
    return result


def reference(v, rate, mat, h):
    def field(t, x):
        omega = rate(t) @ mat[:, :3].T + mat[:, 3]
        return np.cross(x.reshape(-1, 3), omega).ravel()

    sol = solve_ivp(field, (0, h), v.ravel(), method="DOP853", atol=1e-14, rtol=1e-13)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y[:, -1].reshape(-1, 3)


def restrict(save):
    a, b, c = np.random.default_rng(49099).standard_normal((64, 3, 3)).transpose(1, 0, 2) / 4
    v = np.broadcast_to([0.0, 1.0, 0.0], a.shape)
    nodes, weights = leggauss(16)
    test = (weights[:, None] * legvander(nodes, 2) * np.array([1, 3, 5])).T / 2
    raw = dict(a=a, b=b, c=c, first=v)
    scores = []

    def rate(t):
        return a + b * np.cos(t) + c * np.sin(2 * t)

    for p in range(8):
        h = 2.0**-p
        coeff = test @ rate(h * (nodes[:, None, None] + 1) / 2).swapaxes(0, 1)
        raw[f"coeff_{p}"] = coeff
        for kind, seed, mat in bs.queries(49101):
            target = reference(v, rate, mat, h)
            raw[f"target_{p}_{kind}"] = target
            for n in (1, 2, 3):
                left, right = halves(coeff[:, :n], h, mat)
                prediction = (right @ left @ v[..., None])[..., 0]
                raw[f"pred_{p}_{kind}_{n}"] = prediction
                scores.append(
                    dict(h=h, query=kind, seed=seed, size=n * 3, **bs.errors(prediction, target))
                )
    save("smooth", raw)
    return scores
