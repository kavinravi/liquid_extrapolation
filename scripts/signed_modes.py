"""Coarse binary filter and Gaussian linear information for its leading correction."""

import numpy as np

from harness.storage import require
from scripts.bridges import weights


def basis(n, k, q, m):
    require(k > 0 and q > 0 and n % m == 0 and n // m >= 4, "Need at least four samples per block")
    left, right, _ = weights(n, k, q, m, False)
    b = n // m
    u, tri = np.linalg.qr(np.stack((left, right), axis=1), mode="complete")
    t = np.arange(1, b + 1) / b
    a = u.T @ (4 / b * (np.minimum.outer(t, t) - np.outer(t, t))) @ u
    lam, V = np.linalg.eigh(a[2:, 2:])
    V = V[:, ::-1]
    return dict(
        observed=u[:, :2],
        residual=u[:, 2:] @ V,
        transfer=tri[:2],
        small=a[:2, :2],
        cross=V.T @ a[2:, :2],
        lam=lam[::-1],
    )


def likelihood(y, tri, k):
    """Positive transfers with common normalizers retained, indexed by block and case."""
    signs = np.array([-1, 1])
    means = np.stack(np.meshgrid(signs, signs, indexing="ij"), axis=-1) @ tri.T
    logp = np.einsum("mbr,ijr->mbij", y, means) - 0.5 * np.sum(means**2, axis=-1)
    return 0.5 * (1 + np.exp(-k / len(y)) * np.outer(signs, signs)) * np.exp(logp)


def coarse(matrix):
    """Normalized forward probabilities and terminal derivatives for replacing each factor."""
    m, batch = matrix.shape[:2]
    before = np.empty((m + 1, batch, 2))
    before[0] = 0.5
    scales = np.empty((m, batch))
    for i, A in enumerate(matrix):
        row = np.einsum("ni,nij->nj", before[i], A)
        scales[i] = row.sum(1)
        before[i + 1] = row / scales[i, :, None]
    final = before[-1, :, 1] - before[-1, :, 0]
    g = np.array([-1, 1]) - final[:, None]
    out = np.empty_like(scales)
    for i in reversed(range(m)):
        g /= scales[i, :, None]
        out[i] = np.sum(before[i, :, ::-1] * g, axis=1)
        g = np.einsum("nij,nj->ni", matrix[i], g)
    return final, out


def prior(rng, batch, k, m, plan):
    eps = rng.standard_normal((m, batch, 2))
    u = rng.random((m + 1, batch))
    flips = u < -0.5 * np.expm1(-k / m)
    flips[0] = u[0] < 0.5
    sign = np.cumprod(1 - 2 * flips, axis=0, dtype=np.int8)
    tri = plan["transfer"]
    y = eps + np.stack((sign[:-1], sign[1:]), axis=-1) @ tri.T
    _, eta = coarse(likelihood(y, tri, k))
    rms = np.sqrt(np.mean(eta**2, axis=1))
    return dict(eps=eps, u=u, sign=sign, y=y, eta=eta, rms=rms)


def coordinates(x, m, plan):
    # Per case, all eigenvectors of the first block, then all of the second, etc.
    blocks = x.reshape(m, -1, x.shape[1]).transpose(0, 2, 1)
    observed = blocks @ plan["observed"]
    z = (blocks @ plan["residual"]).transpose(1, 0, 2).reshape(x.shape[1], -1)
    return observed, z


def quadratic(y, k, q, plan):
    m, batch, _ = y.shape
    original, eta = coarse(likelihood(y, plan["transfer"], k))
    w = k * q / (4 * m * m) * eta
    a = plan["small"]
    base = original + (w * ((y * (y @ a)).sum(2) - np.trace(a))).sum(0)
    mu = (w.T[:, :, None] * plan["lam"]).reshape(batch, -1)
    linear = (2 * w[:, :, None] * (y @ plan["cross"].T)).transpose(1, 0, 2).reshape(batch, -1)
    return original, eta, base, mu, linear


def take(a, indices):
    return np.take_along_axis(a, indices, axis=1)


def top(score, k):
    require(score.ndim == 2 and 0 <= k <= score.shape[1], "Invalid mode count")
    if not k:
        return np.empty((score.shape[0], 0), dtype=np.int32)
    ids = np.argpartition(-score, k - 1, axis=1)[:, :k]
    order = np.argsort(-take(score, ids), axis=1, kind="stable")
    return take(ids, order).astype(np.int32)


def spectrum(mu, k):
    pos = top(mu, k + 1)
    neg = top(-mu, k + 1)
    a = np.maximum(take(mu, pos), 0)
    b = np.maximum(-take(mu, neg), 0)
    return pos, neg, a, b


def paired(z, linear, spec):
    """At most k mixed observations plus the single scalar in 'last'."""
    pos, neg, a, b = spec
    p, r = a[:, :-1], b[:, :-1]
    denom = np.sqrt(np.where(p + r > 0, p + r, 1))
    x, y = np.sqrt(p) / denom, np.sqrt(r) / denom
    ep, en = pos[:, :-1], neg[:, :-1]
    zp, zn = take(z, ep), take(z, en)
    observed = x * zp - y * zn
    linear_part = ((x * take(linear, ep) - y * take(linear, en)) * observed).sum(1)
    first = ((p - r) * (observed**2 - 1)).sum(1) + linear_part
    # The weights below depend only on the first two batches. This is one dot product.
    weight = linear.copy()
    rows = np.arange(len(z))[:, None]
    scale = 2 * np.sqrt(p * r) * observed
    projection = x * take(linear, ep) - y * take(linear, en)
    weight[rows, ep] += scale * y - projection * x
    weight[rows, en] += scale * x + projection * y
    last = np.einsum("bi,bi->b", weight, z)
    target = np.einsum("bi,bi->b", linear, z) + (p * (zp**2 - 1) - r * (zn**2 - 1)).sum(1)
    np.testing.assert_allclose(first + last, target, atol=2e-13, rtol=1e-10)
    return observed, first, last


def compare(mu, linear, z, prior_score, k, groups):
    """Returns the part beyond the conditional mean and the conditional quadratic risk."""
    batch = len(z)
    require(k >= 2 * groups and k <= z.shape[1], "Budget must include all preliminary directions")
    fixed = top(prior_score[None, :], k)
    short = fixed[:, : k - 2 * groups]
    mag = top(np.abs(mu), k - 1)
    spec = spectrum(mu, k - 1)
    pos, neg, a, b = spec
    mix, first, last = paired(z, linear, spec)
    rz = take(z, fixed)
    lz = np.einsum("bi,bi->b", linear, z)
    total = 2 * np.sum(mu**2, axis=1)

    def part(ids):
        return (take(mu, ids) * (take(z, ids) ** 2 - 1)).sum(1)

    def tail(ids):
        return total - 2 * np.sum(take(mu, ids) ** 2, axis=1)

    p, r = a[:, :-1], b[:, :-1]
    slope = (
        np.sqrt(p) * take(linear, pos[:, :-1]) - np.sqrt(r) * take(linear, neg[:, :-1])
    ) / np.sqrt(np.where(p + r > 0, p + r, 1))
    energy = np.sum(linear**2, axis=1)
    res = dict(
        fixed=part(fixed) + (take(linear, fixed) * rz).sum(1),
        fixed_linear=part(short) + lz,
        magnitude=part(mag) + lz,
        signed=first + last,
        omit=first,
    )
    lower = total - 2 * np.sum(a * a + b * b, axis=1)
    risk = dict(
        fixed=tail(fixed) + energy - np.sum(take(linear, fixed) ** 2, axis=1),
        fixed_linear=tail(short),
        magnitude=tail(mag),
        signed=total - 2 * np.sum(p * p + r * r, axis=1),
        omit=total + energy - 2 * np.sum((p - r) ** 2, axis=1) - np.sum(slope**2, axis=1),
    )
    require(min(v.min() for v in [lower, *risk.values()]) >= -1e-15, "Negative residual variance")
    raw = dict(
        fixed_ids=fixed,
        fixed_z=rz,
        mag_ids=mag,
        mag_z=take(z, mag),
        linear=lz,
        pos=np.where(p > 0, pos[:, :-1], -1),
        neg=np.where(r > 0, neg[:, :-1], -1),
        mix=mix,
        last=last,
        lower=lower,
    )
    require(all(v.shape == (batch,) for v in res.values()), "Invalid output shape")
    return res, risk, raw
