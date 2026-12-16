"""Estimate a switched system by averaging out the unknown prefix of each final label."""

from itertools import combinations_with_replacement

import numpy as np
from numpy.polynomial.legendre import leggauss, legvander
from scipy.linalg import expm, solve

from harness.storage import require

CENTER = 0.825
HALF = 0.725
RADIUS = 2.1
K = 55
DEGREE = 3


def terms(m):
    return np.array(
        [
            np.bincount(idx, minlength=m)
            for k in range(DEGREE + 1)
            for idx in combinations_with_replacement(range(m), k)
        ]
    )


def polynomial(z):
    return legvander(z, DEGREE) * np.sqrt(2 * np.arange(DEGREE + 1) + 1)


def control(x, z, y, powers):
    """Two-fold cross-fitting. The residual never uses its own observation for training."""
    matrix = np.ones((len(z), len(powers)))
    for j in range(z.shape[1]):
        matrix *= polynomial(z[:, j])[:, powers[:, j]]
    half = len(z) // 2
    require(len(z) == 2 * half and half >= 4 * len(powers), "Unbalanced control sample")
    residual = np.empty_like(y)
    weights = []
    for a, b in ((slice(half), slice(half, None)), (slice(half, None), slice(half))):
        design = (matrix[a, :, None] * x[a, None, :]).reshape(half, -1)
        gram = design.T @ design
        gram.flat[:: len(gram) + 1] += 1e-8
        w = solve(gram, design.T @ y[a], assume_a="pos")
        w /= np.maximum(1, np.linalg.norm(w, axis=0))
        w = w.reshape(len(powers), 4, -1)
        weights.append(w)
        predicted = (matrix[b] @ w.reshape(len(powers), -1)).reshape(half, 4, -1)
        residual[b] = y[b] - np.einsum("nd,ndk->nk", x[b], predicted)
    return residual, np.stack(weights)


def tests(z, slopes):
    """Positive interior weights, and their negative derivatives in physical time."""
    x = z[:, 0:1]
    b = 1 - x * x
    e = np.exp(z @ slopes.T) / np.sqrt(len(slopes))
    value = np.column_stack((e, np.ones(len(x)), z))
    derivative = 2 * x * value
    derivative[:, : len(slopes)] -= b * e * slopes[:, 0]
    derivative[:, len(slopes) + 1] -= b[:, 0]
    return b * value, derivative / HALF


def integrals(powers, i, slopes):
    """Integrals of each suffix test times every control polynomial by separability."""
    z, w = leggauss(16)
    poly = polynomial(z) * (w / 2)[:, None]
    m = powers.shape[1] - i
    k = len(slopes)
    zero = (powers[:, :i].sum(axis=1) == 0)[:, None]
    weight = np.ones((len(powers), k + m + 1)) * zero
    for j in range(1, m):
        factor = np.ones((len(z), k + m + 1))
        factor[:, :k] = np.exp(z[:, None] * slopes[:, j])
        factor[:, k + 1 + j] = z
        weight *= (poly.T @ factor)[powers[:, j + i]]
    base = np.zeros((len(z), m))
    base[:, 0] = z
    u, v = tests(base, slopes)
    for h in (u, v):
        h[:, k + 2 :] = h[:, k : k + 1]
    return np.stack([weight * (poly.T @ h)[powers[:, i]] for h in (u, v)])


def moments(x, t, y):
    """Each target column is a distinct fit. Only the input design is shared."""
    z = (t - CENTER) / HALF
    powers = terms(t.shape[1])
    res, weights = control(x, z, y, powers)
    n, count = y.shape
    samples = (x[:, :, None] * np.column_stack((y, res))[:, None, :]).reshape(n, -1) / n
    mean = samples.sum(axis=0).reshape(4, 2, count)
    mean[:, 1, :] += weights[:, 0].mean(axis=0)
    data = dict(mean=mean.transpose(1, 2, 0), control=weights, residual=res)
    rng = np.random.default_rng(57334)
    for i in range(t.shape[1]):
        slopes = rng.normal(size=(K, t.shape[1] - i))
        slopes *= rng.random((K, 1)) ** (1 / slopes.shape[1]) / np.linalg.norm(
            slopes, axis=1, keepdims=True
        )
        val, der = tests(z[:, i:], slopes)
        c = (np.vstack((val.T, der.T)) @ samples).reshape(2, val.shape[1], 4, 2, count)
        integral = integrals(powers, i, slopes)
        c[:, :, :, 1, :] += np.einsum(
            "rec,edk->rcdk", integral, weights.mean(axis=0), optimize=True
        )
        data[f"block_{i}"] = c.transpose(3, 4, 0, 2, 1)
    return data


def cone(a, skew):
    b = (a - a.T) / 2
    if skew:
        return b
    v, u = np.linalg.eigh((a + a.T) / 2)
    return b + (u * np.minimum(0, v)) @ u.T


def project(a, skew):
    b = cone(a, skew)
    return b / max(1, np.linalg.norm(b) / RADIUS)


def fit_block(x, y, skew, tol=0.00005):
    """Bounded regression with a residual certificate from the projection normal."""
    h = x @ x.T
    c = y @ x.T
    eigen, axes = np.linalg.eigh(h)
    if eigen[-1] == 0:
        return np.zeros_like(c), [0, 0, 0, 0, np.linalg.norm(y)]
    rho = np.sqrt(eigen[-1] * max(eigen[0], eigen[-1] * 1e-6))
    inverse = np.linalg.inv(h + rho * np.eye(4))
    b = project(c @ inverse, skew)
    u = np.zeros_like(b)
    for j in range(1, 100001):
        previous = b
        a = (c + rho * (b - u)) @ inverse
        b = project(a + u, skew)
        u += a - b
        if j == 1 or j % 5 == 0:
            # The difference of two feasible columns has norm at most 2R in any basis.
            e = np.linalg.norm((b @ h - c + rho * u) @ axes, axis=0)
            size = np.divide(e, eigen, out=np.full_like(e, 2 * RADIUS), where=eigen > 0)
            size = np.minimum(size, 2 * RADIUS)
            gap = (2 * e - eigen * size) @ size
            if gap <= tol**2:
                return b, [eigen[0], eigen[-1], j, max(gap, 0), np.linalg.norm(b @ x - y)]
            if j % 20 == 0:
                # Balance residuals in poorly excited directions. Keep the unscaled dual fixed.
                primal = np.linalg.norm(a - b)
                dual = np.linalg.norm(b - previous)
                scale = 2 if primal > 8 * dual else 0.5 if dual > 8 * primal else 1
                if scale != 1 and 1e-8 < scale * rho / eigen[-1] < 10:
                    rho *= scale
                    u /= scale
                    inverse = np.linalg.inv(h + rho * np.eye(4))
    raise RuntimeError(f"Uncertified regression gap {gap}")


def average(a):
    # Top right block integrates the exponential, including singular generators.
    b = np.zeros((8, 8))
    b[:4, :4] = a
    b[:4, 4:] = np.eye(4)
    return expm((CENTER - HALF) * a) @ expm((2 * HALF) * b)[:4, 4:] / (2 * HALF)


def fit(data, commands, corrected, column, skew):
    prefix = np.eye(4)
    groups = [[] for _ in range(3)]
    paths = [prefix]
    pre, stats = [], []
    for i, a in enumerate(commands):
        block = np.linalg.inv(prefix) @ data[f"block_{i}"][int(corrected), column]
        groups[a].append(block)
        matrix, info = fit_block(*block, skew)
        pre.append(matrix)
        stats.append(info)
        prefix = prefix @ average(matrix)
        paths.append(prefix)
    sensor = np.linalg.solve(prefix, data["mean"][int(corrected), column])
    sensor /= max(1, np.linalg.norm(sensor))
    shared = []
    for group in groups:
        matrix, info = fit_block(*np.concatenate(group, axis=-1), skew)
        shared.append(matrix)
        stats.append(info)
    return dict(
        rates=np.stack(shared),
        sensor=sensor,
        prefix=np.stack(paths),
        preliminary=np.stack(pre),
        diagnostics=np.array(stats),
    )


def basis(times):
    """Power table for exp(t A) using two squarings. Here t ||A|| / 4 <= 2.45."""
    require(np.min(times) >= 0 and np.max(times) <= 4.66, "Outside the timing envelope")
    return np.polynomial.polynomial.polyvander(times / 4, 28)


def powers(rates):
    require(
        rates.shape == (3, 4, 4) and np.linalg.norm(rates, axis=(1, 2)).max() <= RADIUS + 1e-9,
        "Generator bound",
    )
    steps = np.empty((3, 29, 4, 4))
    steps[:, 0] = np.eye(4)
    for j in range(1, 29):
        steps[:, j] = (steps[:, j - 1] @ rates) / j
    return steps.reshape(3, 29, 16)


def trajectory(start, commands, features, coeff):
    """Rows execute in chronological order. Training shares one order across rows."""
    whole = commands.ndim == 1
    state = start
    for j, a in enumerate(commands if whole else commands.T):
        if whole:
            block = features[:, j] @ coeff[a]
        else:
            block = np.empty((len(state), 16))
            for k in range(3):
                mask = a == k
                block[mask] = features[mask, j] @ coeff[k]
        block = block.reshape(-1, 4, 4)
        block = block @ block
        state = np.einsum("nd,nde->ne", state, block @ block)
    return state
