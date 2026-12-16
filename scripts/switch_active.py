"""Identify a continuous-time recurrent model from adaptive scalar end measurements."""

import numpy as np
from scipy.linalg import expm, logm

from harness.storage import require
from scripts.motifs_fit import RADIUS, fit_block, project

D, Q = 4, 3
BOUND = 1.05
IDENTITY = np.eye(D)
FLOOR = 1e-12


def ball(x, radius=1.0):
    return x * (radius / max(radius, np.linalg.norm(x)))


def residual(x, basis):
    for _ in range(2):
        x = x - basis @ (basis.T @ x)
    return x


def rotation_column(b, previous, size, read, angle):
    # The unmeasured coordinate has a known sign for an angle less than pi/2.
    j = previous.shape[1]
    frame = np.linalg.qr(np.column_stack((previous, b)), mode="complete")[0]
    c = frame[:, j]
    if b @ c < 0:
        c = -c
    span = frame[:, j + 1 :]
    measured = span @ read(span) if span.size else np.zeros(D)
    r = ball(measured, np.sin(angle) * size) / size
    return r + np.sqrt(max(0.0, 1 - r @ r)) * c


def explore(ask, tau, skew, root=()):
    """ask(word, starts) returns one end scalar per row, and has no other interface."""
    angle = tau * BOUND
    require(0 < angle < np.pi / 2 and root in ((), (0,), (1,), (2,)), "Clock or anchor")
    basis = np.zeros((D, D))
    output = np.zeros((Q, D, D))
    scales = np.zeros(D)

    def measure(word, columns):
        answer = np.asarray(ask(word, 2 * columns.T), dtype=float)
        require(
            answer.shape == (columns.shape[1],) and np.isfinite(answer).all(), "Invalid response"
        )
        return answer / 2

    start = ball(measure(root, IDENTITY))
    choices = {root: start}
    words = []
    for j in range(D):
        projected = {w: residual(x, basis[:, :j]) for w, x in choices.items()}
        word = max(projected, key=lambda w: np.linalg.norm(projected[w]))
        size = np.linalg.norm(projected[word])
        if size <= FLOOR:
            break
        b = projected[word] / size
        scales[j] = size
        basis[:, j] = b
        x = choices.pop(word)
        words.append(word)
        weights = basis[:, :j].T @ x
        for a in range(Q):
            child = (a,) + word
            previous = output[a, :, :j]
            known = previous @ weights

            def read(columns):
                return measure(child, columns)

            if skew:
                u = rotation_column(b, previous, size, read, angle)
            else:
                u = ball(read(IDENTITY) - known, size) / size
            output[a, :, j] = u
            choices[child] = known + size * u
    return dict(start=start, basis=basis, scales=scales, output=output), words


def regression(x, y, skew, tol):
    # Diagonalizing the design before forming normal equations preserves its zero modes.
    frame, scales, right = np.linalg.svd(x, full_matrices=False)
    target = frame.T @ y @ right.T
    inverse = np.divide(1, scales, out=np.zeros_like(scales), where=scales > FLOOR)
    matrix = project(target * inverse, skew)
    gap = np.linalg.norm(matrix * scales - target) ** 2
    if gap <= tol**2:
        stats = [scales[-1] ** 2, scales[0] ** 2, 0, gap, 0.0]
    else:
        matrix, stats = fit_block(np.diag(scales), target, skew, tol)
    matrix = frame @ matrix @ frame.T
    stats[-1] = np.linalg.norm(matrix @ x - y)
    return matrix, stats


def recover(data, tau, skew, root=(), tol=1e-6):
    """The discrete and continuous fits use the same certified convex solver."""
    require(
        0 < tau * BOUND < np.pi / 2 and tol > 0 and root in ((), (0,), (1,), (2,)),
        "Invalid clock or tolerance",
    )
    c = np.exp(-BOUND * tau) * np.cos(BOUND * tau)
    x = data["basis"] * data["scales"]
    require(
        x.ndim == 2
        and x.shape[0] == D
        and x.shape[1] >= D
        and data["output"].shape == (Q, *x.shape)
        and data["start"].shape == (D,)
        and all(np.isfinite(v).all() for v in data.values()),
        "Invalid discrete observations",
    )
    discrete, rates, diagnostics = [], [], []
    for cols in data["output"]:
        y = cols * data["scales"]
        # cI - V is dissipative exactly when the symmetric part of V is at least cI.
        b, stats = regression(x, c * x - y, False, tol)
        step = c * IDENTITY - b
        a = logm(step)
        require(np.isrealobj(a) and np.isfinite(a).all(), "Invalid logarithm")
        rate, stats2 = regression(x, a @ x / tau, skew, tol)
        require(np.linalg.norm(rate) <= RADIUS + 1e-10, "Rate estimate exceeded bound")
        discrete.append(step)
        rates.append(rate)
        diagnostics.append([stats, stats2])
    sensor = data["start"]
    if root:
        sensor = ball(expm(-tau * rates[root[0]]) @ sensor)
    return dict(
        rates=np.stack(rates),
        sensor=sensor,
        discrete=np.stack(discrete),
        diagnostics=np.array(diagnostics),
    )
