"""Calibrate B from first readings, then infer A from a later scalar observation."""

from itertools import product

import numpy as np
from numpy.polynomial import chebyshev as cheb

from harness.storage import require
from turns import TAU


def estimate(inputs, targets):
    """No task identifiers, true coefficients or evaluation examples enter here."""
    require(
        inputs.shape[1:] == (4, 5) and len(inputs) and targets.shape == (len(inputs), 4, 1),
        "Expected four readings",
    )
    z, y, x = inputs[:, 0, :3].T.astype(float)
    cmd = inputs[..., 3]
    require(
        np.all(cmd == cmd[0]) and tuple(cmd[0]) in ((1, 1, 0, 0), (1, 0, 1, 0)), "Unknown order"
    )
    t = inputs[:, 0, 4].astype(float)
    first = targets[:, 0, 0].astype(float)
    one = t == 1
    design = np.stack((x, y), axis=1)
    (c, s), _, rank, _ = np.linalg.lstsq(design[one], first[one], rcond=None)
    require(rank == 2, "Insufficient B observations")
    b = np.arctan2(-s, c)
    phase = TAU * (t - t.round())
    residuals = [
        x * np.cos(b * t + k * phase) - y * np.sin(b * t + k * phase) - first for k in (0, 1)
    ]
    loss = np.mean(np.square(residuals), axis=1)
    q = float(np.argmin(loss)) if np.any(phase) else 0.5
    trace_b = []
    for i in range(4):
        angle = b * t + q * phase
        X = x * np.cos(angle) - y * np.sin(angle)
        Y = x * np.sin(angle) + y * np.cos(angle)
        trace_b.append([b, np.mean((X - first) ** 2)])
        if i < 3:
            g = -Y * t
            b += g @ (first - X) / (g @ g)
    if cmd[0, 1] == 1:
        # No observation is sensitive to A. Use the prespecified prior on its magnitude.
        pars = np.array([0.9, 0.0, 0.24**2, 0.0, 0.0])
        p = 0.5
        trace_a = np.empty((0, 6))
    else:
        p = 1.0
        u, v = inputs[:, 1:3, 4].T.astype(float)
        angle = b * v + q * TAU * (v - v.round())
        C, D = np.cos(angle), np.sin(angle)
        measured = targets[:, 2, 0].astype(float) - C * X
        one = u == 1
        basis = cheb.chebvander(X[one], 8) * D[one, None]
        design = np.hstack((-Y[one, None] * basis, z[one, None] * basis))
        fit, _, rank, _ = np.linalg.lstsq(design, measured[one], rcond=None)
        require(rank == 18, "Insufficient A observations")
        grid = np.linspace(-0.9, 0.9, 41)
        re, im = fit.reshape(2, 9) @ cheb.chebvander(grid, 8).T
        w = np.polynomial.polynomial.polyfit(grid, np.arctan2(im, re), 1)
        rate = np.polynomial.polynomial.polyfit(grid, -np.log(np.hypot(im, re)), 2)
        pars = np.r_[w, rate]
        trace_a = []
        for i in range(6):
            a, c, r, s, h = pars
            angle = (a + c * X) * u
            amp = D * np.exp(-(r + X * (s + X * h)) * u)
            predicted = amp * (z * np.sin(angle) - Y * np.cos(angle))
            err = measured - predicted
            trace_a.append([*pars, np.mean(err**2)])
            if i < 5:
                dw = u * amp * (z * np.cos(angle) + Y * np.sin(angle))
                dl = -u * predicted
                jac = np.column_stack((dw, dw * X, dl, dl * X, dl * X**2))
                pars += np.linalg.lstsq(jac, err, rcond=None)[0]
    point = np.r_[b, pars, p, q]
    require(np.isfinite(point).all(), "Nonfinite calibration")
    return point, dict(b_loss=loss, b_trace=np.array(trace_b), a_trace=np.asarray(trace_a))


def ideal(law, order, schedule):
    a, b, c, d, e, sign, k = law
    return np.array(
        [
            b,
            a,
            c,
            d * d,
            2 * d * e,
            e * e,
            (sign + 1) / 2 if order == "shown" else 0.5,
            k if schedule == "stagger" else 0.5,
        ]
    )


def predict(inputs, point, local=False):
    b, a, c, r, s, h, p, q = point
    if local:
        sign = 2 * p - 1
        turn = q
    else:
        choices = [
            (i, j, m * n)
            for (i, m), (j, n) in product(((-1, 1 - p), (1, p)), ((0, 1 - q), (1, q)))
            if m * n
        ]
        sign, turn, weights = np.array(choices).T
    z, y, x = [v[:, None] for v in inputs[:, 0, :3].T.astype(float)]
    outputs = []
    for cmd, t in inputs[:, :, 3:].astype(float).transpose(1, 2, 0):
        t = t[:, None]
        clock = np.exp(1j * b * t) * (1 + turn * np.expm1(1j * TAU * (t - t.round())))
        rate = np.maximum(0, r + x * (s + h * x))
        theta = t * (a + c * x)
        spin = np.exp(-t * rate) * (np.cos(theta) + 1j * sign * np.sin(theta))
        w = (x + 1j * y) * clock
        v = (y + 1j * z) * spin
        is_b = cmd[:, None] == 1
        x, y, z = (
            np.where(is_b, w.real, x),
            np.where(is_b, w.imag, v.real),
            np.where(is_b, z, v.imag),
        )
        outputs.append(x[:, 0] if local else x @ weights)
    return np.stack(outputs, 1)[..., None]
