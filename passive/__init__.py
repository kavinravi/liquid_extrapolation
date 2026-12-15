"""Recover a residual field from random single-rate interval observations."""

import numpy as np
from scipy.interpolate import make_lsq_spline
from scipy.optimize import least_squares, minimize_scalar

from pulses import Piecewise, enforce, speeds


def linear(u, y, h):
    """Fit a stable linear field and unknown gain by full-trajectory least squares."""
    # Applying one orthogonal transform to paired inputs and outputs preserves the loss.
    a, b = np.hsplit(np.linalg.qr(np.c_[u, y].astype(float), mode="r"), 2)
    trace = []

    def residual(p):
        rate, gain = p
        fraction = -np.expm1(-rate * h)
        z = np.zeros(len(a))
        error = np.empty_like(a)
        for i, drive in enumerate(a.T):
            mean = drive - (drive - z) * (fraction / (h * rate))
            error[:, i] = gain * mean - b[:, i]
            z += (drive - z) * fraction
        trace.append([rate, gain, np.sqrt(np.sum(error**2) / y.size)])
        return error.ravel()

    result = least_squares(residual, [1.5, 0.45], bounds=([0.1, 0.2], [100, 0.9]), gtol=1e-13)
    if not result.success:
        raise ArithmeticError(result.message)
    rate, gain = result.x
    grid = np.linspace(-2, 2, 5)
    return dict(gain=gain, grid=grid, rate=rate, field=rate * grid, trace=np.array(trace))


def curve(x, y):
    """Cubic least squares, allowing a jump in the second derivative at zero."""
    order = x.argsort()
    x, y = x[order], y[order]
    if len(x) < 26 or not x[12] < 0 < x[-13]:
        raise ValueError("Need observations on both sides of zero")
    knots = np.linspace(x[0], x[-1], min(385, 1 + int(np.sqrt(len(x)))))
    # Discard poorly supported edge knots and avoid duplicating a central knot.
    idx = np.searchsorted(x, knots)
    inside = (idx > 12) & (idx < len(x) - 12) & (abs(knots) > 0.6 * (knots[1] - knots[0]))
    # A repeated maximum can have a left insertion point far from the last row.
    inside[[0, -1]] = False
    t = np.sort(np.r_[[x[0]] * 4, knots[inside], 0, 0, [x[-1]] * 4])
    fit = make_lsq_spline(x, y, t)
    if not np.isfinite(fit.c).all():
        raise ValueError("Ill-conditioned calibration")
    return fit


def pairs(u, y, gain, grid, first):
    x = u - y / gain
    f = grid - first / gain
    if np.min(np.diff(f)) <= 0:
        raise ValueError("Noninvertible first response")
    left, right = x[:, :-1], x[:, 1:]
    keep = (right >= f[0]) & (right <= f[-1])
    return left[keep], np.interp(right[keep], f, grid) - np.diff(u, axis=1)[keep]


def profile(u, y, grid, first):
    # The first four steps include two pairs after the initial one.
    u, y = (v[:4096, :4] for v in (u, y))
    low = max(0.2, np.max(np.diff(first)) / (grid[1] - grid[0]) / 0.97)
    if low >= 0.9:
        raise ValueError("No feasible gain")
    trace = []

    def objective(gain):
        x, target = pairs(u, y, gain, grid, first)
        if min(np.count_nonzero(x > 0), np.count_nonzero(x < 0)) < 13:
            # A wrong gain can compress the central range down to a few observations.
            error = np.inf
        else:
            fit = curve(x, target)
            error = np.mean((fit(x) - target) ** 2)
        trace.append([gain, len(x), error])
        return error

    options = np.linspace(low, 0.9, 9)
    i = np.argmin([objective(c) for c in options])
    if not np.isfinite(trace[i][2]):
        raise ValueError("No gain has enough central observations")
    a, b = options[max(i - 1, 0)], options[min(i + 1, 8)]
    result = minimize_scalar(objective, bounds=(a, b), method="bounded", options={"xatol": 1e-11})
    if not result.success:
        raise ArithmeticError(result.message)
    return min(trace, key=lambda row: row[2])[0], np.array(trace)


def recover(u, y, h, *, gain=None, extend=True):
    u, y = np.asarray(u, float), np.asarray(y, float)
    if not (
        y.shape == u.shape
        and u.ndim == 2
        and len(u) >= 128
        and u.shape[1] >= 3
        and np.isfinite(y).all()
        and np.max(abs(u)) <= 1
        and 0 < h < np.inf
    ):
        raise ValueError("Invalid calibration bank")
    first_fit = curve(u[:, 0], y[:, 0])
    grid = np.linspace(-1, 1, 32769)
    first = first_fit(grid) - first_fit(0.0)
    trace = np.empty((0, 3))
    if gain is None:
        gain, trace = profile(u, y, grid, first)
    if not 0 < gain < 1:
        raise ValueError("Invalid gain")
    x, target = pairs(u, y, gain, grid, first)
    t = curve(x, target)
    f = grid - first / gain
    r, labels = u[:, 0], u[:, 0] - y[:, 0] / gain
    if extend:
        left = u[:, :-1] - y[:, :-1] / gain
        keep = (left >= max(f[0], x.min())) & (left <= min(f[-1], x.max()))
        r = np.r_[r, t(left[keep]) + np.diff(u, axis=1)[keep]]
        labels = np.r_[labels, (u[:, 1:] - y[:, 1:] / gain)[keep]]
    response = curve(r, labels)
    knots = np.linspace(-2, 2, 8193)
    mean = response(knots.clip(r.min(), r.max())) - response(0.0)
    covered = (knots >= r.min()) & (knots <= r.max()) & (mean >= x.min()) & (mean <= x.max())
    inside = np.flatnonzero(covered)
    if len(inside) <= 128 or np.any(np.diff(inside) != 1):
        raise ValueError("Insufficient joint support")
    points = knots.clip(knots[inside[0]], knots[inside[-1]])
    mean = response(points) - response(0.0)
    slope = response(points, 1).clip(0.03, 1)
    field = (points - t(mean)) / (h * slope)
    # Extend only from the region with evidence for both F and T.
    for i, direction in ((inside[0], -1), (inside[-1], 1)):
        j = i - direction * 128
        tail = direction * (knots - knots[i]) > 0
        rate = (field[i] - field[j]) / (knots[i] - knots[j])
        field[tail] = field[i] + rate.clip(0.1, 100) * (knots[tail] - knots[i])
    return dict(
        field=enforce(knots, field, 0.1),
        gain=gain,
        grid=knots,
        trace=trace,
        coverage=[r.min(), r.max(), x.min(), x.max()],
        support=points[[0, -1]],
        pairs=len(x),
        readings=len(r),
        F=mean,
        derivative=slope,
    )


def predict(fit, commands):
    """Scale the drive and field together to cover residuals in [-2,2]."""
    if commands.ndim != 3 or commands.shape[-1] != 2 or np.max(abs(commands[..., 0])) > 1:
        raise ValueError("Expected drives in [-1,1] and durations")
    x = commands.astype(float)[..., [0, 0, 1]]
    x[..., 0] *= 0.5
    return speeds(Piecewise(fit["field"] / 2), x, 2 * fit["gain"]) - 1
