"""One-change mixtures and their conditional linear correction on unmeasured coordinates."""

import numpy as np

from harness.storage import require
from scripts.signed_modes import basis, likelihood, paired, spectrum, take, top


def design(n, k, q, m):
    plan = basis(n, k, q, m)
    b = n // m
    index = np.arange(b)
    shifts = np.sqrt(q / n) * np.where(index[None, :] < index[:, None], 1, -1)
    plan["A"] = shifts @ plan["observed"]
    plan["R"] = shifts @ plan["residual"]
    require(plan["lam"].min() >= 0, "Expected a positive bridge covariance")
    return plan


def weights(y, k, plan):
    """Off-diagonal transfers resolved by first change position and starting sign."""
    matrix = likelihood(y, plan["transfer"], k)
    a = plan["A"]
    w = (-0.5 * np.expm1(-k / len(y)) / len(a)) * np.exp(-0.5 * np.sum(a * a, axis=1))
    v = y @ a.T
    plus, minus = np.exp(v) * w, np.exp(-v) * w
    matrix[..., 1, 0] = plus.sum(-1)
    matrix[..., 0, 1] = minus.sum(-1)
    return matrix, plus, minus


def forward(matrix):
    m, batch = matrix.shape[:2]
    before = np.empty((m + 1, batch, 2))
    scales = np.empty((m, batch))
    before[0] = 0.5
    for i, block in enumerate(matrix):
        row = np.einsum("bi,bij->bj", before[i], block)
        scales[i] = row.sum(1)
        before[i + 1] = row / scales[i, :, None]
    return before[-1, :, 1] - before[-1, :, 0], before[:-1], scales


def coefficients(matrix, plus, minus):
    """Derivative of the terminal posterior with respect to each path multiplier at 1."""
    value, alpha, scales = forward(matrix)
    g = np.array([-1, 1]) - value[:, None]
    sensitivity = np.empty_like(alpha)
    for i in reversed(range(len(matrix))):
        g /= scales[i, :, None]
        sensitivity[i] = alpha[i] * g[:, ::-1]
        g = np.einsum("bij,bj->bi", matrix[i], g)
    return value, plus * sensitivity[..., 1, None], minus * sensitivity[..., 0, None]


def blocks(z, m):
    return z.reshape(len(z), m, -1).transpose(1, 0, 2)


def unrestricted(z, r, transfers, terms):
    """Diagnostics only. Both answers here use all of the observations."""
    mat, plus, minus = transfers
    base, cp, cm = terms
    v = blocks(z, len(mat)) @ r.T
    offset = 0.5 * np.sum(r**2, axis=1)
    a, b = np.expm1(v - offset), np.expm1(-v - offset)
    full = mat.copy()
    full[..., 1, 0] += (plus * a).sum(-1)
    full[..., 0, 1] += (minus * b).sum(-1)
    return forward(full)[0], base + (cp * a + cm * b).sum((0, 2))


def last_direction(r, terms, selected=None, diagonal=None):
    """Compute the affine rule from prior measurements alone. Each shift lives in one block."""
    base, cp, cm = terms
    if selected is None:
        return base, (cp - cm) @ r
    dot = blocks(selected, len(cp)) @ r.T
    offset = 0.5 * (blocks(diagonal, len(cp)) @ (r.T**2))
    pos, neg = np.expm1(dot - offset), np.expm1(-dot - offset)
    value = base + (cp * pos + cm * neg).sum((0, 2))
    return value, (cp * (1 + pos) - cm * (1 + neg)) @ r


def read(direction, z):
    return np.einsum("mbr,mbr->b", direction, blocks(z, len(direction)))


def projection(shape, spec, mixed, width):
    """Reconstruct Pz and diag(P) without reading any unmeasured coordinates."""
    pos, neg, a, b = (v[:, :-1] for v in spec)
    require(np.all((pos // width != neg // width) | (a * b == 0)), "A pair crosses its own block")
    denom = np.sqrt(np.where(a + b > 0, a + b, 1.0))
    x, y = np.sqrt(a) / denom, -np.sqrt(b) / denom
    selected, diagonal = np.zeros(shape), np.zeros(shape)
    rows = np.arange(len(mixed))[:, None]
    for idx, weight in ((pos, x), (neg, y)):
        selected[rows, idx] += weight * mixed
        diagonal[rows, idx] += weight**2
    return selected, diagonal


def adaptive(z, plan, terms, mu, linear, base, count):
    require(0 <= count < z.shape[1], "Budget must include the preliminary and last observations")
    spec = spectrum(mu, count)
    pos, neg, a, b = spec
    mixed, first, last = paired(z, linear, spec)
    raw = dict(
        mix=mixed,
        pos=np.where(a[:, :-1] > 0, pos[:, :-1], -1),
        neg=np.where(b[:, :-1] > 0, neg[:, :-1], -1),
        quadratic_pre=base + first,
        quadratic_last=last,
        quadratic=base + first + last,
    )
    r = plan["R"]
    for method in ("signed", "magnitude"):
        if method == "signed":
            selected, diag = projection(z.shape, spec, mixed, r.shape[1])
        else:
            ids = top(abs(mu), count)
            obs = take(z, ids)
            raw.update(ids=ids, magnitude_obs=obs)
            selected, diag = np.zeros_like(z), np.zeros_like(z)
            np.put_along_axis(selected, ids, obs, axis=1)
            np.put_along_axis(diag, ids, 1, axis=1)
        pre, w = last_direction(r, terms, selected, diag)
        last = read(w, z - selected)
        raw[method + "_pre"] = pre
        raw[method + "_last"] = last
        raw[method] = pre + last
    return raw
