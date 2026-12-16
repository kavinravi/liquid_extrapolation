"""Learn a four-dimensional state from nonlinear resets and one scalar at the end."""

import numpy as np
from scipy.linalg import solve

from harness.storage import require
from scripts import motifs_curvature as gn, motifs_fit as weak


def control(h, z, y, powers):
    """Cross-fit a quadratic polynomial of time, linear in the reset dictionary."""
    n, d = h.shape
    half = n // 2
    require(len(y) == len(z) == n == half * 2 and half >= d * len(powers), "Insufficient data")
    table = np.ones((n, len(powers)))
    for j in range(z.shape[1]):
        table *= weak.polynomial(z[:, j])[:, powers[:, j]]
    residual, weights = np.empty_like(y), []
    for a, b in ((slice(half), slice(half, None)), (slice(half, None), slice(half))):
        design = (table[a, :, None] * h[a, None, :]).reshape(half, -1)
        gram = design.T @ design
        gram.flat[:: len(gram) + 1] += 1e-8
        coef = solve(gram, design.T @ y[a], assume_a="pos")
        coef /= np.maximum(1, np.linalg.norm(coef, axis=0))
        weights.append(coef.reshape(len(powers), d, -1))
        pred = (table[b] @ coef.reshape(len(powers), -1)).reshape(half, d, -1)
        residual[b] = y[b] - np.einsum("nd,ndk->nk", h[b], pred)
    return residual, np.stack(weights)


def moments(h, t, y):
    """All degree-two controls and the same suffix tests as in the known-start experiment."""
    z = (t - weak.CENTER) / weak.HALF
    powers = weak.terms(t.shape[1])
    powers = powers[powers.sum(axis=1) <= 2]
    residual, weights = control(h, z, y, powers)
    n, d = h.shape
    count = y.shape[1]
    sample = (h[:, :, None] * np.column_stack((y, residual))[:, None, :]).reshape(n, -1) / n
    mean = sample.sum(axis=0).reshape(d, 2, count)
    mean[:, 1] += weights[:, 0].mean(axis=0)
    data = dict(mean=mean.transpose(1, 2, 0), control=weights, residual=residual)
    rng = np.random.default_rng(57334)
    for i in range(t.shape[1]):
        slopes = rng.normal(size=(weak.K, t.shape[1] - i))
        slopes *= rng.random((weak.K, 1)) ** (1 / slopes.shape[1]) / np.linalg.norm(
            slopes, axis=1, keepdims=True
        )
        v, w = weak.tests(z[:, i:], slopes)
        a = (np.vstack((v.T, w.T)) @ sample).reshape(2, v.shape[1], d, 2, count)
        a[:, :, :, 1] += np.einsum(
            "rec,edk->rcdk", weak.integrals(powers, i, slopes), weights.mean(axis=0), optimize=True
        )
        data[f"block_{i}"] = a.transpose(3, 4, 0, 2, 1)
    return data


def compress(data, order, corrected, col):
    """Keep the leading observation directions. Do not use held-out labels or truth."""
    key = int(corrected), col
    mean = data["mean"][key]
    blocks = {f"block_{i}": data[f"block_{i}"][key] for i in range(len(order))}
    stack = np.column_stack((mean, *(m for a in blocks.values() for m in a)))
    u, s, _ = np.linalg.svd(stack, full_matrices=False)
    u = u[:, :4]
    small = {k: (u.T @ a)[None, None] for k, a in blocks.items()}
    small["mean"] = (u.T @ mean)[None, None]
    result = weak.fit(small, order, False, 0, False)
    return result | dict(u=u, singular=s)


def polar(u):
    a, _, b = np.linalg.svd(u, full_matrices=False)
    return a @ b


def vector(u, theta):
    return np.concatenate((theta, u.ravel()))


def unpack(v):
    return v[52:].reshape(-1, 4), v[:52]


def constrain(v, free):
    u, theta = unpack(v)
    if free:
        a, s, b = np.linalg.svd(u, full_matrices=False)
        u = (a * np.minimum(s, 2.0)) @ b
    else:
        u = polar(u)
    return vector(u, gn.constrain(theta, "direct"))


def align(v, reference):
    """Rotate all three parts by the same orthogonal change of latent coordinates."""
    u, theta = unpack(v)
    q = polar(u.T @ reference)
    a = gn.unpack(theta, "direct")[0]
    return vector(u @ q, gn.pack(q.T @ theta[:4], q.T @ a @ q, "direct"))


def predict(v, h, order, basis, free, grad=True):
    u, theta = unpack(v)
    x = h @ u
    out = gn.predict(theta, "direct", x, order, basis, grad)
    if not grad:
        return out
    value, jac = out
    p = gn.series(gn.unpack(theta, "direct")[0], False)[0]
    z = np.broadcast_to(theta[:4], x.shape)
    for a, t in zip(order[::-1], basis[::-1], strict=True):
        z = np.einsum("bij,bj->bi", (t @ p[a]).reshape(-1, 4, 4), z)
    # Rotations inside the chosen subspace are already represented by g and A.
    features = h if free else h - x @ u.T
    du = features[:, :, None] * z[:, None, :]
    return value, np.column_stack((jac, du.reshape(len(x), -1)))


def joint(v, h, order, t, y, free=False, size=256):
    """One pass of damped Gauss–Newton on the shared subspace and dynamics."""
    require(
        len(y) == len(h) == len(t) and len(y) % size == 0 and len(v) == 52 + 4 * h.shape[1],
        "Wrong dimensions",
    )
    damping = 0.01
    basis = gn.basis(t)
    trace = {
        k: [] for k in ("theta", "step", "proposal", "residual", "trial", "damping", "accepted")
    }
    v = constrain(v, free)
    for i in range(0, len(y), size):
        b = slice(i, i + size)
        args = (h[b], order, basis[:, b], free)
        p, jac = predict(v, *args)
        err = p - y[b]
        normal = jac.T @ jac
        normal.flat[:: len(v) + 1] += size * damping
        step = np.linalg.solve(normal, -jac.T @ err)
        proposal = constrain(v + step / max(1, np.linalg.norm(step) / 0.5), free)
        trial = predict(proposal, *args, grad=False) - y[b]
        accept = trial @ trial < err @ err
        for k, val in zip(trace, (v, step, proposal, err, trial, damping, accept), strict=True):
            trace[k].append(val)
        if accept:
            v = proposal
            damping = max(1e-6, damping * 0.7)
        else:
            damping = min(1e3, damping * 3)
    arrays = {k: np.asarray(vals) for k, vals in trace.items()}
    require(all(np.isfinite(a).all() for a in arrays.values()), "Nonfinite update")
    return v, arrays


def average(final, trace, free=False):
    """Align the last 64 proposed updates before projection and averaging."""
    reference = unpack(final)[0]
    step = trace["step"][-64:]
    raw = trace["theta"][-64:] + step / np.maximum(
        1, np.linalg.norm(step, axis=1, keepdims=True) / 0.5
    )
    aligned = np.stack([align(v, reference) for v in raw])
    return constrain(aligned.mean(axis=0), free)
