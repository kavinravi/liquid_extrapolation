"""Estimate a signed speed using late scalar readings with an optional terminal change."""

import numpy as np

from harness.storage import require
from readouts import TAU

SIGNS = np.array([-1.0, 1.0])
GRID = np.concatenate((np.linspace(-1.1, -0.9, 9), np.linspace(0.9, 1.1, 9)))


def basis(v):
    return np.stack((np.cos(TAU * v), np.sin(TAU * v)), -1)


def displacement(y, t, params, gradient=False):
    u, k, c, s = params
    a = TAU * (y + 0.5 * k * t)
    co, si = np.cos(a), np.sin(a)
    f = t * np.sinc(k * t)
    h = f * (c * co + s * si)
    g = f * (-c * si + s * co)
    value = u * t + h
    if not gradient:
        return value, TAU * g
    require(np.all((k * t > 0) & (k * t < 1)), "Calibration derivative requires interior durations")
    dk = (np.pi * t / np.tan(np.pi * k * t) - 1 / k) * h + np.pi * t * g
    return value, np.column_stack((t, dk, f * co, f * si))


def calibrate(a, b):
    """The last half of the A records and all B records can be shared across suffix designs."""
    xa, ya, t, r = a
    x, y, v, z = b
    p = 0.43
    phase = np.linalg.lstsq(basis(xa + p * t), r, rcond=None)[0]
    psi = np.arctan2(phase[1], phase[0]) / TAU
    path_a, path_b = [], []
    for i in range(7):
        arg = TAU * (xa + p * t - psi)
        err = r - np.cos(arg)
        path_a.append([p, psi, np.mean(err**2)])
        if i < 6:
            J = -TAU * np.sin(arg)[:, None] * np.column_stack((t, -np.ones_like(t)))
            h = np.linalg.lstsq(J, err, rcond=None)[0]
            p, psi = np.clip(p + h[0], 0.38, 0.48), psi + h[1]
    par = np.array([0.87, 0.36, 0.0, 0.0])
    for i in range(11):
        delta, J = displacement(y, v, par, True)
        arg = TAU * (x + delta - psi)
        err = z - np.cos(arg)
        path_b.append([*par, np.mean(err**2)])
        if i < 10:
            J *= -TAU * np.sin(arg)[:, None]
            step = np.linalg.lstsq(J, err, rcond=None)[0]
            par = np.clip(par + step, [0.77, 0.31, -0.44, -0.44], [0.97, 0.41, 0.44, 0.44])
    return np.r_[p, psi, par], np.asarray(path_a), np.asarray(path_b)


def moments(x, y, t, b, r):
    """Choose the larger of the secondary A harmonic and the switched mixed harmonic."""

    def estimate(mask, argument):
        if not mask.any():
            return np.zeros(6)
        phase = 2 * np.exp(-1j * TAU * argument[mask]) * r[mask]
        v = np.clip((t[mask] - 1.5) * 10, -1, 1)
        w = (1 - v**2) ** 2
        dw = -40 * v * (1 - v**2)
        D = w @ phase / len(v)
        N = -dw @ phase / len(v)
        speed = (N / (1j * TAU * D)).real if abs(D) > 0 else 0.0
        return np.array([D.real, D.imag, N.real, N.imag, np.sqrt(len(v)) * abs(D), speed])

    return np.stack((estimate(b == 0, x), estimate(b == 0, y), estimate(b > 0, x + y)))


def moment_speed(trace):
    p = np.clip(trace[0, -1], 0.38, 0.48)
    return trace[1, -1] if trace[1, -2] >= trace[2, -2] else trace[2, -1] - p


def clip_speed(d, binary):
    sign = 1 if d >= 0 else -1
    return sign if binary else sign * np.clip(abs(d), 0.9, 1.1)


def model(x, y, t, b, d, param):
    """Broadcast over candidate speeds in the trailing sample dimension."""
    p, psi, _, k, _, _ = param
    v = y + d * (t - b)
    delta, slope = displacement(v, b, param[2:])
    arg = TAU * (x + p * (t - b) + delta - psi)
    f = basis(v + k * b)
    return np.cos(arg), f, -np.sin(arg) * slope


def profiles(data, speeds, param, sensor=None):
    """Profile the unknown two coefficients of the y mode by least squares at each speed."""
    x, y, t, b, z = data
    speeds = np.atleast_1d(speeds)
    mu, f, slope = model(x, y, t, b, speeds[:, None], param)
    u = z - mu
    transpose = f.swapaxes(-1, -2)
    if sensor is None:
        gram = transpose @ f
        coeff = np.linalg.solve(gram, transpose @ u[..., None])[..., 0]
    else:
        coeff = np.broadcast_to(sensor, (len(speeds), 2))
    residual = u - (f @ coeff[..., None])[..., 0]
    derivative = (
        TAU * (t - b) * (slope + f[..., 0] * coeff[:, 1, None] - f[..., 1] * coeff[:, 0, None])
    )
    if sensor is None:
        active = np.linalg.solve(gram, transpose @ derivative[..., None])
        derivative -= (f @ active)[..., 0]
    norm = (derivative**2).sum(1)
    correction = np.divide(
        (derivative * residual).sum(1), norm, out=np.zeros_like(norm), where=norm > 1e-14
    )
    return np.column_stack((speeds, coeff, np.sum(residual**2, axis=1), correction))


def fit(data, binary, param, sensor=None):
    grid = profiles(data, SIGNS if binary else GRID, param, sensor)
    row = grid[np.argmin(grid[:, 3])]
    if binary:
        return row, grid
    trace = [grid]
    for _ in range(3):
        d = np.sign(row[0]) * np.clip(abs(row[0]) + np.sign(row[0]) * row[-1], 0.9, 1.1)
        trial = profiles(data, [d], param, sensor)
        trace.append(trial)
        if trial[0, 3] < row[3]:
            row = trial[0]
    return row, np.vstack(trace)


def predict(test, d, param, coef):
    """The last input gives the order, 0 for AB and 1 for BA."""
    x, y, t, a = test
    p, psi, _, k, _, _ = param
    delta, _ = displacement(y + (1 - a) * d * t, t, param[2:])
    return np.cos(TAU * (x + p * t + delta - psi)) + basis(y + (d + k) * t) @ coef


def sign_average(test, param, trace, noise):
    require(
        trace.shape == (2, 5) and np.array_equal(trace[:, 0], SIGNS) and noise > 0,
        "Wrong hypotheses",
    )
    a, b = (predict(test, d, param, [c, s]) for d, c, s, _, _ in trace)
    odds = (trace[0, 3] - trace[1, 3]) / (2 * noise**2)
    probability = np.exp(-np.logaddexp(0.0, -odds))
    return a + probability * (b - a), probability
