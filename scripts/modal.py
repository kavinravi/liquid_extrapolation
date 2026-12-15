"""Common-clock estimates from a pair of switched transitions at 31 and 33 ticks."""

from itertools import product
import numpy as np

from aliasing import BASE

DURATIONS = np.array([31, 33])


def rates(z, real, slow=False):
    """Fit one log per tick for each matched mode. Real scalar modes cannot rotate."""
    if not np.isfinite(z).all() or (np.abs(z) <= 1e-12).any():
        raise ArithmeticError("Vanishing or invalid sampled eigenvalue")
    phi = np.angle(z)
    phi[:, real] = 0
    if not slow:
        # The nearest integer fixes 31*n33 - 33*n31. Solutions differ by a whole turn per tick.
        k = np.rint((33 * phi[0] - 31 * phi[1]) / (2 * np.pi)).astype(int)
        n31 = (-16 * k + 15) % 31 - 15
        n33 = (k + 33 * n31) // 31
        phi += 2 * np.pi * np.stack([n31, n33])
    denom = DURATIONS @ DURATIONS
    speed = DURATIONS @ phi / denom
    decay = DURATIONS @ np.log(np.abs(z)) / denom
    return np.minimum(decay, 0) + 1j * speed


def spectral(w, ticks, *, slow=False):
    """Estimate a common clock within each mode. Keep the shared basis between switches."""
    ticks = np.asarray(ticks)
    if ticks.ndim != 1 or not np.issubdtype(ticks.dtype, np.integer) or np.any(ticks < 0):
        raise ValueError("Expected nonnegative integer ticks")
    n = w.shape[-1] - 1
    maps = np.empty((len(ticks), 2, n, n + 1))
    diagnostics = []
    for mode in range(2):
        a, b = w[:, mode, :n, :n], w[:, mode, :n, -1]
        eigen, v = np.linalg.eig(a.mean(0))
        inv = np.linalg.inv(v)
        z = np.diagonal(inv @ a @ v, axis1=-2, axis2=-1)
        lam = rates(z, np.isreal(eigen), slow)
        coeff = 1 - np.exp(DURATIONS[:, None] * lam)
        denom = (np.abs(coeff) ** 2).sum(0)
        numer = (coeff.conj() * (b @ inv.T)).sum(0)
        center = np.divide(numer, denom, out=np.zeros_like(numer), where=denom > 0)

        def reconstruct(t):
            step = np.exp(t[:, None] * lam)
            m = (v * step[:, None, :]) @ inv
            offset = ((1 - step) * center) @ v.T
            h = np.concatenate((m, offset[..., None]), -1)
            if not np.isfinite(h).all() or np.abs(h.imag).max(initial=0) > 1e-9 * max(
                1.0, np.abs(h).max(initial=0)
            ):
                raise ArithmeticError("Invalid real reconstruction")
            return h.real

        maps[:, mode] = reconstruct(ticks)
        res = reconstruct(DURATIONS) - w[:, mode, :n]
        diagnostics.append(
            dict(
                mode=mode,
                condition=float(np.linalg.cond(v)),
                fit_error=float(np.linalg.norm(res)),
                fast=int((np.abs(lam.imag) * 32 > np.pi).sum()),
                negative_real=int((z[:, np.isreal(eigen)].real < 0).sum()),
            )
        )
    return maps, diagnostics


def rollout(maps, ticks, c, x):
    """Apply only the current command, preserving scalar response and hidden state."""
    u, m, d = x.double().numpy().transpose(2, 0, 1)
    time = d * (32 / BASE)
    index = np.searchsorted(ticks, time)
    if (
        (index >= len(ticks)).any()
        or not np.array_equal(ticks[index], time)
        or not np.isin(m, [0, 1]).all()
    ):
        raise ValueError("Unsupported evaluation command")
    state = np.zeros((len(x), len(c) + 1))
    y = np.empty((*u.shape, 1))
    for j in range(u.shape[1]):
        state[:, -1] = u[:, j]
        mat = maps[index[:, j], m[:, j].astype(int)]
        state[:, :-1] = (mat @ state[..., None])[..., 0]
        y[:, j, 0] = state[:, :-1] @ c
    return y


def regress_five(x, y):
    """First impulse response of every observed word through length five."""
    drive, mode, t = x[:, :5].double().numpy().transpose(2, 0, 1)
    ticks = t * (32 / BASE)
    if not np.isin(ticks, DURATIONS).all() or not np.isin(mode, [0, 1]).all():
        raise ValueError("Expected training commands only")
    action = (ticks - 31 + mode).astype(int)
    labels = y[:, :5, 0].double().numpy()
    out = {}
    code = np.zeros(len(x), dtype=int)
    for j in range(5):
        code = 4 * code + action[:, j]
        order = np.argsort(code, kind="stable")
        ends = np.bincount(code, minlength=4 ** (j + 1)).cumsum()
        start = 0
        for word, end in zip(product(range(4), repeat=j + 1), ends, strict=True):
            take = order[start:end]
            coeff, _, rank, _ = np.linalg.lstsq(drive[take, : j + 1], labels[take, j], rcond=None)
            if rank != j + 1:
                raise ArithmeticError("Insufficient excitation")
            out[word] = coeff[0]
            start = end
    return out


def from_words(moments, rank):
    """Realize in one basis using all nonempty prefixes and all suffixes up to length two."""
    prefixes = list(product(range(4), repeat=1)) + list(product(range(4), repeat=2))

    def block(middle):
        return np.array([[moments[p + middle + s] for p in prefixes] for s in [(), *prefixes]])

    u, s, v = np.linalg.svd(block(()), full_matrices=False)
    if not 1 <= rank <= len(s) or s[rank - 1] <= s[0] * 1e-12:
        raise ArithmeticError("Insufficient Hankel rank")
    root = np.sqrt(s[:rank])
    obs, reach = u[:, :rank] * root, root[:, None] * v[:rank]
    shifted = np.stack([block((a,)) for a in range(4)])
    w = np.tile(np.eye(rank + 1), (4, 1, 1))
    w[:, :rank, :rank] = np.linalg.pinv(obs) @ shifted @ np.linalg.pinv(reach)
    w[:, :rank, -1] = reach[:, :4].T
    return w.reshape(2, 2, rank + 1, rank + 1), obs[0], s
