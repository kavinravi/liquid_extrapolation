"""Phase estimation and sensitivity at the predicted state, in radians."""

import numpy as np
from scipy.special import jv

from harness.storage import require


def moment(x, y, amplitude):
    """First harmonic of the response to a marked command in an iid word."""
    n, length, _ = x.shape
    phi = 8 * jv(2, amplitude) / amplitude**2
    slope = -8 * jv(3, amplitude) / amplitude
    time = np.arange(length)
    weight = slope * phi**time * ((1 + phi) / 2) ** (length - 1 - time)
    z = x[:, 0, :2].astype(float)
    j = x[:, -1, 8:10].argmax(1)
    a = z[np.arange(n), 1 - j]
    q = z[np.arange(n), j] + x[:, -1, 10]
    u, v = x[..., 6:8].astype(float).transpose(2, 0, 1)
    s, c = np.sin(a)[:, None], np.cos(a)[:, None]
    proj = np.stack((u * s + v * c, u * c - v * s), axis=2)
    r = np.sqrt(2) * np.sin(q) * y
    k = x[..., 2:6].argmax(2)
    w = np.where(k // 2 != j[:, None], weight, 0.0)
    total = np.bincount(k.ravel(), weights=(w * w).ravel(), minlength=4)
    require((total > 0).all(), "Missing motion type")
    obs = proj * (w * r[:, None])[..., None]
    return np.stack(
        [
            np.bincount(k.ravel(), weights=d.ravel(), minlength=4) / total
            for d in obs.transpose(2, 0, 1)
        ],
        axis=-1,
    )


def path(x, theta):
    """Yield both angles and their phase Jacobian after every update."""
    row = np.arange(len(x))
    z = x[:, 0, :2].astype(float)
    jac = np.zeros((len(x), 2, 4))
    for token in x.transpose(1, 0, 2):
        k = token[:, 2:6].argmax(1)
        i = k // 2
        j = 1 - i
        a = z[row, i] + theta[k]
        s, c = np.sin(a), np.cos(a)
        u, v = token[:, 6:8].astype(float).T * token[:, -1]
        z[row, j] += u * s + v * c
        slope = u * c - v * s
        jac[row, j] += slope[:, None] * jac[row, i]
        jac[row, j, k] += slope
        yield z, jac


def response(state, query):
    z, jac = state
    row = np.arange(len(z))
    i = query[:, 0:2].argmax(1)
    a = z[row, i] + query[:, 2]
    return np.sqrt(2) * np.cos(a), jac[row, i], -np.sqrt(2) * np.sin(a)


def objective(x, y, theta):
    for state in path(x, theta):
        pass
    pred, jac, slope = response(state, x[:, -1, 8:11])
    err = pred - y
    g = jac * slope[:, None]
    return err @ err, g.T @ err, g.T @ g


def solve(objective, theta, steps=8):
    """Small Gauss–Newton solve with backtracking. Retain sufficient statistics for every proposal."""
    trace = []

    def evaluate(trial):
        loss, grad, gram = objective(trial)
        require(np.isfinite(loss) and np.isfinite(gram).all(), "Invalid fit")
        trace.append(np.r_[trial, loss, grad, gram.ravel()])
        return loss, grad, gram

    best = evaluate(theta)
    accepted = [0]
    for _ in range(steps):
        step = np.linalg.solve(best[2], best[1])
        if np.max(abs(step)) < 2e-15:
            break
        for _ in range(8):
            other = theta - step
            score = evaluate(other)
            if score[0] < best[0]:
                theta, best = other, score
                accepted.append(len(trace) - 1)
                break
            step *= 0.5
        else:
            break
    return theta, best[2], dict(trace=np.array(trace), accepted=np.array(accepted))


def forecasts(x, theta, cov, lengths):
    """Predict at nested prefixes with the same query. No labels enter this calculation."""
    scale = np.sqrt(np.linalg.eigvalsh(cov)[-1])
    for t, (z, jac) in enumerate(path(x, theta), 1):
        if t in lengths:
            pred, g, _ = response((z, jac), x[:, -1, 8:11])
            var = ((g @ cov) * g).sum(1)
            # Changing both channels of an axis translates the initial coordinate.
            tangent = jac.reshape(len(x), 2, 2, 2).sum(-1) + np.eye(2)
            norm = np.linalg.norm(tangent, axis=(1, 2))
            keep = norm * scale < 1
            yield (
                t,
                dict(
                    point=pred,
                    gate=pred * keep,
                    soft=pred * np.exp(-var / 2),
                    jac=g,
                    norm=norm,
                    variance=var,
                    kept=keep,
                ),
            )


def ensemble(x, theta, cov, lengths, draws):
    """Antithetic Gaussian phase samples shared across questions."""
    offsets = draws @ np.linalg.cholesky(cov).T
    shifted = theta + np.concatenate((offsets, -offsets))
    z = np.broadcast_to(x[:, 0, None, :2], (len(x), len(shifted), 2)).astype(float)
    row = np.arange(len(x))
    h = x[:, -1, 8:10].argmax(1)
    for step, token in enumerate(x.transpose(1, 0, 2), 1):
        k = token[:, 2:6].argmax(1)
        i = k // 2
        a = z[row, :, i] + shifted[:, k].T
        z[row, :, 1 - i] += token[:, 11:12] * (
            token[:, 6:7] * np.sin(a) + token[:, 7:8] * np.cos(a)
        )
        if step in lengths:
            yield step, np.sqrt(2) * np.cos(z[row, :, h] + x[:, -1, 10:11])
