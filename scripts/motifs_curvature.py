"""Fit the existing four-dimensional cell to scalar labels by damped Gauss–Newton."""

import numpy as np
import torch

from harness.storage import require
from motifs.models import Shared
from scripts.motifs_fit import RADIUS, project

LOWER = np.tril_indices(4, -1)
TRIANGLE = np.tril_indices(4)
DEGREE = 32


def unpack(theta, kind):
    """Coordinates are three times the PyTorch parameters, or the matrices themselves."""
    if kind == "direct":
        return theta[4:].reshape(3, 4, 4), None
    require(
        kind in ("skew", "full") and theta.size == (22 if kind == "skew" else 52), "Invalid cell"
    )
    k = np.zeros((3, 4, 4))
    k[:, *LOWER] = theta[4:22].reshape(3, 6)
    a = k - k.transpose(0, 2, 1)
    if kind == "skew":
        return a, None
    factor = np.zeros_like(a)
    factor[:, *TRIANGLE] = theta[22:].reshape(3, 10)
    return a - factor @ factor.transpose(0, 2, 1), factor


def pack(g, a, kind):
    if kind == "direct":
        return np.r_[g, a.ravel()]
    sym = (a + a.transpose(0, 2, 1)) / 2
    out = np.r_[g, (a - sym)[:, *LOWER].ravel()]
    if kind == "full":
        # QR gives a triangular square root even at rank-deficient solutions.
        w, u = np.linalg.eigh(-sym)
        s = u * np.sqrt(w.clip(min=0))[:, None, :]
        factor = np.linalg.qr(s.transpose(0, 2, 1), mode="r").transpose(0, 2, 1)
        out = np.r_[out, factor[:, *TRIANGLE].ravel()]
    np.testing.assert_allclose(unpack(out, kind)[0], a, atol=1e-12, rtol=0)
    return out


def inject(theta, kind):
    """Load a result into the unchanged native class, including the sensor."""
    if kind == "direct":
        theta = pack(theta[:4], unpack(theta, kind)[0], "full")
        kind = "full"
    model = Shared(kind).double()
    with torch.no_grad():
        torch.nn.utils.vector_to_parameters(torch.from_numpy(theta / 3), model.parameters())
    return model


def initial(seed, kind):
    torch.manual_seed(seed)
    model = Shared("full" if kind == "direct" else kind)
    theta = torch.nn.utils.parameters_to_vector(model.parameters()).detach().double().numpy() * 3
    return pack(theta[:4], unpack(theta, "full")[0], kind) if kind == "direct" else theta


def constrain(theta, kind):
    out = theta.copy()
    out[:4] /= max(1, np.linalg.norm(out[:4]))
    a = unpack(theta, kind)[0]
    if kind == "direct":
        out[4:] = np.stack([project(m, False) for m in a]).ravel()
    else:
        scale = np.maximum(1, np.linalg.norm(a, axis=(1, 2)) / RADIUS)
        out[4:22].reshape(3, 6)[:] /= scale[:, None]
        if kind == "full":
            out[22:].reshape(3, 10)[:] /= np.sqrt(scale[:, None])
    return out


def series(a, grad):
    """Coefficients of exp(t A) and their derivatives in all 16 matrix directions."""
    p = np.empty((DEGREE + 1, 3, 4, 4))
    p[0] = np.eye(4)
    if grad:
        e = np.eye(16).reshape(16, 4, 4)
        dp = np.empty((DEGREE + 1, 3, 16, 4, 4))
        dp[0] = 0
    for j in range(1, len(p)):
        p[j] = p[j - 1] @ a / j
        if grad:
            dp[j] = (dp[j - 1] @ a[:, None] + p[j - 1, :, None] @ e) / j
    return (
        p.transpose(1, 0, 2, 3).reshape(3, -1, 16),
        dp.transpose(1, 0, 2, 3, 4).reshape(3, -1, 256) if grad else None,
    )


def basis(t):
    require(t.ndim == 2 and t.min() >= 0 and t.max() <= 1.551, "Invalid training times")
    return np.ascontiguousarray(np.polynomial.polynomial.polyvander(t.T, DEGREE))


def predict(theta, kind, x, order, features, grad=True):
    a, factor = unpack(theta, kind)
    require(np.linalg.norm(a, axis=(1, 2)).max() <= RADIUS + 1e-10, "Invalid generator")
    p, dp = series(a, grad)
    prefix, steps = [x], []
    for cmd, t in zip(order, features, strict=True):
        steps.append((t @ p[cmd]).reshape(-1, 4, 4))
        prefix.append(np.einsum("bi,bij->bj", prefix[-1], steps[-1]))
    value = prefix[-1] @ theta[:4]
    if not grad:
        return value
    suffix = np.broadcast_to(theta[:4], x.shape)
    jac = np.zeros((len(x), 3, 16))
    for j in reversed(range(len(order))):
        cmd = order[j]
        d = (features[j] @ dp[cmd]).reshape(len(x), 16, 16)
        outer = (prefix[j][:, :, None] * suffix[:, None, :]).reshape(-1, 16)
        jac[:, cmd] += np.einsum("bpi,bi->bp", d, outer)
        suffix = np.einsum("bij,bj->bi", steps[j], suffix)
    if kind == "direct":
        return value, np.column_stack((prefix[-1], jac.reshape(len(x), -1)))
    m = jac.reshape(len(x), 3, 4, 4)
    mt = m.swapaxes(-1, -2)
    cols = [prefix[-1], (m - mt)[:, :, *LOWER].reshape(len(x), -1)]
    if factor is not None:
        cols.append((-(m + mt) @ factor)[:, :, *TRIANGLE].reshape(len(x), -1))
    return value, np.column_stack(cols)


def fit(theta, kind, x, order, t, y, size=256, damping=0.01):
    """One pass in bank order. Evaluate each trial update on that same batch."""
    require(len(y) == len(t) == len(x) and len(y) % size == 0, "Unbalanced batches")
    theta = constrain(theta, kind)
    features = basis(t)
    trace = {
        k: [] for k in ("theta", "step", "proposal", "residual", "trial", "damping", "accepted")
    }
    for j in range(0, len(x), size):
        b = slice(j, j + size)
        args = (kind, x[b], order, features[:, b])
        pred, jac = predict(theta, *args)
        err = pred - y[b]
        h = jac.T @ jac
        h.flat[:: len(theta) + 1] += damping * size
        step = np.linalg.solve(h, -jac.T @ err)
        proposal = constrain(theta + step / max(1, np.linalg.norm(step) / 0.5), kind)
        trial = predict(proposal, *args, grad=False) - y[b]
        accepted = trial @ trial < err @ err
        for k, v in zip(trace, (theta, step, proposal, err, trial, damping, accepted), strict=True):
            trace[k].append(v)
        if accepted:
            theta = proposal
            damping = max(1e-6, 0.7 * damping)
        else:
            damping = min(1e3, 3 * damping)
    data = {k: np.array(v) for k, v in trace.items()}
    require(all(np.isfinite(z).all() for z in data.values()), "Nonfinite optimizer state")
    return theta, data
