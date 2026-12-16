"""Recover a hidden wiring and velocity series from noisy terminal labels."""

from itertools import combinations

import numpy as np
from scipy.special import hyp0f1

from harness.storage import require

WIRINGS = np.array([[int(k in pair) for k in range(4)] for pair in combinations(range(4), 2)])


def characteristic(r, derivative=False):
    """Projection of a uniform unit vector in R^5."""
    z = -r * r / 4
    return -r / 5 * hyp0f1(3.5, z) if derivative else hyp0f1(2.5, z)


def basis(angle, degree, derivative=False):
    h = np.arange(1, degree + 1)
    t = angle[..., None] * h
    features = np.stack((np.cos(t), np.sin(t)), -1)
    if derivative:
        features = features[..., ::-1] * (h[:, None] * [-1, 1])
    intercept = np.full((*angle.shape, 1), float(not derivative))
    return np.concatenate(
        (intercept, np.sqrt(t.dtype.type(2)) * features.reshape(*angle.shape, -1)), -1
    )


def moment(x, y, degree, first=False):
    """Conditional response to a marked command, allowing every position as a mark."""
    n = len(x)
    k = x[..., 2:6].argmax(2)
    u = x[..., 6:11].astype(float) * x[..., 14:15]
    r = np.linalg.norm(u, axis=2)
    require(np.all(r > 0) and y.shape == (n,), "Expected nonzero pulses and scalar labels")
    j = x[:, -1, 11:13].argmax(1)
    z = x[:, 0, :2].astype(float)
    q = z[np.arange(n), j] + x[:, -1, 13]
    phi = characteristic(r)
    blind = np.stack([np.where(a[k] != j[:, None], phi, 1).prod(1) for a in WIRINGS])
    blind *= np.sqrt(2) * np.cos(q)
    losses = np.mean((blind - y) ** 2, axis=1)
    choice = losses.argmin()
    axes = WIRINGS[choice]
    move = axes[k] != j[:, None]
    # Prefix motion of the held axis attenuates each incoming harmonic separately.
    decay = characteristic(r[..., None] * np.arange(degree + 1))
    before = np.where(move[..., None], 1, decay).cumprod(1)
    # The marked step is excluded from the decay on the queried axis.
    weight = np.where(move, phi, 1)
    remain = np.ones_like(weight)
    remain[:, 1:] = weight[:, :-1].cumprod(1)
    remain[:, :-1] *= weight[:, :0:-1].cumprod(1)[:, ::-1]
    w = characteristic(r, True) * remain * move * (np.sqrt(2) * np.sin(q))[:, None]
    if first:
        w[:, 1:] = 0
    w = (w[..., None] * before).repeat(2, axis=2)[..., 1:]
    f = basis(z[np.arange(n), 1 - j], degree)
    response = u * ((y - blind[choice])[:, None] / r)[..., None]
    raw = []
    for a in range(4):
        row, t = np.nonzero(k == a)
        ww = w[row, t]
        norm = (ww**2).sum(0)
        require(np.all(norm > 0), "No information on one command")
        raw.append(response[row, t].T @ (f[row] * ww) / norm)
    return axes, np.stack(raw), losses


def rollout(x, axes, table, jacobian=False):
    """Terminal cosine and, on request, the gradient of the queried final angle."""
    n = len(x)
    degree = table.shape[-1] // 2
    row = np.arange(n)
    dtype = table.dtype
    z = x[:, 0, :2].astype(dtype)
    history = []
    for token in x.transpose(1, 0, 2):
        k = token[:, 2:6].argmax(1)
        i = axes[k]
        u = token[:, 6:11].astype(dtype) * token[:, 14:15]
        angle = z[row, i]
        f = basis(angle, degree)
        a = np.einsum("ij,ijk->ik", u, table[k])
        z[row, 1 - i] += (a * f).sum(1)
        if jacobian:
            slope = (a * basis(angle, degree, True)).sum(1)
            history.append((k, i, u, f, slope))
    j = x[:, -1, 11:13].argmax(1)
    phase = z[row, j] + x[:, -1, 13]
    scale = np.sqrt(dtype.type(2))
    pred = scale * np.cos(phase)
    if not jacobian:
        return pred
    grad = np.zeros((n, *table.shape), dtype=dtype)
    adjoint = np.eye(2, dtype=dtype)[j]
    for k, i, u, f, slope in reversed(history):
        delta = adjoint[row, 1 - i]
        grad[row, k] += (delta[:, None] * u)[:, :, None] * f[:, None, :]
        adjoint[row, i] += delta * slope
    return pred, grad.reshape(n, -1), -scale * np.sin(phase)


def objective(x, y, axes, table):
    pred, grad, slope = rollout(x, axes, table, True)
    grad *= slope[:, None]
    err = pred - y
    return err @ err, grad.T @ err, grad.T @ grad


def smooth(raw):
    """Euclidean projection onto the integrated squared-speed ball for each command."""
    out = raw.copy()
    freq2 = ((1 + np.arange(raw.shape[2])) // 2) ** 2
    for a in out:
        if (a**2 * freq2).sum() <= 1:
            continue
        lo, hi = 0.0, np.linalg.norm(a)
        for _ in range(60):
            x = (lo + hi) / 2
            if ((a / (1 + x * freq2)) ** 2 * freq2).sum() > 1:
                lo = x
            else:
                hi = x
        a /= 1 + hi * freq2
    return out


def select(table, cov, n):
    """Retain complete harmonic groups using the linearized likelihood and a BIC penalty."""
    modes = (1 + np.arange(table.shape[2])) // 2
    selected = np.zeros_like(table, bool)
    for k in range(len(table)):
        for h in np.unique(modes):
            keep = np.zeros_like(table, bool)
            keep[k, :, modes == h] = True
            a = table[keep]
            block = cov[np.ix_(keep.ravel(), keep.ravel())]
            if a @ np.linalg.solve(block, a) > len(a) * np.log(n):
                selected |= keep
    return selected


def estimate(x, y, axes, start, noise, steps, mask=None):
    from scripts.mixing_fit import solve

    if mask is None:
        mask = np.ones_like(start, bool)
    active = np.flatnonzero(mask)
    require(len(active) > 0, "Empty approximation space")

    def unpack(theta):
        a = np.zeros_like(start)
        a[mask] = theta
        return a

    def restricted(theta):
        loss, grad, gram = objective(x, y, axes, unpack(theta))
        return loss, grad[active], gram[np.ix_(active, active)]

    theta, gram, trace = solve(restricted, start[mask], steps)
    cov = np.zeros((start.size, start.size))
    cov[np.ix_(active, active)] = np.linalg.inv(gram) * noise**2
    return unpack(theta), cov, trace | dict(active=active)


def forecast(x, axes, table, cov):
    """Plug-in and linearized Gaussian posterior predictive means."""
    point, grad, _ = rollout(x, axes, table, True)
    grad = grad.astype(float, copy=False)
    var = ((grad @ cov) * grad).sum(1)
    require(np.all(var >= 0), "Negative linearized variance")
    return dict(point=point, soft=point * np.exp(-var / 2), variance=var)
