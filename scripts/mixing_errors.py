"""Simulate coupled errors in the frame of the true trajectory."""

import numpy as np

from harness.storage import require


def probes(seed, n, length, amplitude=3.0):
    rng = np.random.default_rng([59217, seed])
    k = rng.integers(4, size=(length, n), dtype=np.int8)
    z = rng.standard_normal((length, n, 6))
    uv = amplitude * z[:, :, :2] / np.linalg.norm(z, axis=2, keepdims=True)
    return k, uv


def relative(k, uv, error, cov, lengths, dtype=np.float64):
    """Average over the query axis and angle analytically. Keep one row per actual test word."""
    n = k.shape[1]
    eye = np.eye(4, dtype=dtype)
    row = np.arange(n)
    a = np.asarray(error, dtype=dtype)
    diff = np.zeros((n, 2), dtype=dtype)
    jac = np.zeros((n, 2, 4), dtype=dtype)
    scale = np.sqrt(np.linalg.eigvalsh(cov)[-1])
    require(scale > 0 and np.linalg.eigvalsh(cov)[0] > 0, "Nonpositive covariance")
    for t, (kind, wd) in enumerate(zip(k, uv, strict=True), 1):
        i = kind // 2
        j = 1 - i
        r = diff[row, i] + a[kind]
        w, z = wd.T
        s = np.sin(r)
        h = -2 * np.sin(r / 2) ** 2
        diff[row, j] += w * h + z * s
        tangent = z * (1 + h) - w * s
        jac[row, j] += tangent[:, None] * (jac[row, i] + eye[kind])
        if t in lengths:
            start = jac.reshape(n, 2, 2, 2).sum(3) + np.eye(2)
            norm = np.sqrt((start * start).sum((1, 2)))
            var = ((jac @ cov) * jac).sum(2)
            require((var >= 0).all() and np.isfinite(var).all(), "Numerical variance error")
            shrink = np.exp(-0.5 * var)
            missed = 4 * np.sin(diff / 2) ** 2
            keep = scale * norm < 1
            point = missed.mean(1)
            soft = ((1 - shrink) ** 2 + shrink * missed).mean(1)
            yield (
                t,
                dict(
                    point=point.astype(float),
                    soft=soft.astype(float),
                    gate=np.where(keep, point, 1.0).astype(float),
                    coverage=keep,
                    delta=diff.astype(float, copy=True),
                    variance=var.astype(float),
                    log_norm=np.log(norm).astype(float),
                ),
            )


def original(k, uv, angles, theta):
    """Reconstruct a word using the true initial angles, solely for validation."""
    z = angles.astype(float)
    x = np.zeros((*k.T.shape, 12))
    x[:, 0, :2] = z
    x[..., 2:6] = np.eye(4)[k.T]
    x[..., 11] = 1
    row = np.arange(len(z))
    for t, (kind, wd) in enumerate(zip(k, uv, strict=True)):
        i = kind // 2
        a = z[row, i] + theta[kind]
        s, c = np.sin(a), np.cos(a)
        w, d = wd.T
        x[:, t, 6] = s * w + c * d
        x[:, t, 7] = c * w - s * d
        z[row, 1 - i] += w
    return x, z
