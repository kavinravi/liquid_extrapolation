"""Fit a four-command experiment and a continuous step forecast using only short traces."""

import json
import numpy as np
from scipy.linalg import toeplitz
from scipy.optimize import linprog

from harness.storage import require
from plants import advance
from scripts.compare import write_csv
from scripts.sweep_summary import OUT

# Time in thousandths, input levels in thousandths, forecast coefficients in 1e-5.
TIMES = (*range(0, 1900, 50), *range(1900, 2300, 25), *range(2300, 2401, 10))
UNITS = 100000
HOLD = 325
TOL = 0.005
DEST = OUT / "probe_curve"


def traces(first, second):
    """Only the first three nonzero endpoints are observed from each reference."""
    a, b = np.meshgrid(first, second)
    a, b = a.reshape(-1, 1), b.reshape(-1, 1)
    t = HOLD * np.arange(1, 4) / 1000
    signal, actuator = advance("lag", 0, 0, 1, 0, t, a, b)
    return np.where(b == 0, actuator, signal)


def extend(readings, times):
    """Prony's recurrence on the residual. A double root gives a linear prefactor."""
    z = np.asarray(readings, dtype=float)
    require(z.ndim == 2 and z.shape[1] == 3 and np.isfinite(z).all(), "Bad traces")
    a, b, c = 1 - z.T
    det = b - a**2
    direct = abs(det) < 1e-10
    s = np.where(direct, 2 * a, (c - a * b) / np.where(direct, 1, det))
    p = a * s - b
    gap = s**2 - 4 * p
    require((gap >= -1e-9).all(), "Complex roots in references")
    delta = np.sqrt(np.maximum(gap, 0))
    low, high = (s - delta) / 2, (s + delta) / 2
    require((low > 0).all() and (high < 1).all(), "Invalid decay")
    x = np.asarray(times)[:, None] / HOLD
    slope = np.where(
        delta < 1e-6,
        x * low ** (x - 1),
        (high**x - low**x) / np.where(delta < 1e-6, 1, delta),
    )
    prediction = 1 - (low**x + (a - low) * slope)
    require(np.isfinite(prediction).all(), "Invalid extrapolation")
    return prediction.T


def solve(c, rows, rhs, bounds=(None, None)):
    fit = linprog(
        c,
        A_ub=rows,
        b_ub=rhs,
        bounds=bounds,
        options={
            "primal_feasibility_tolerance": 1e-10,
            "dual_feasibility_tolerance": 1e-10,
        },
    )
    require(fit.success and np.isfinite(fit.x).all(), "No optimal solution")
    return fit.x


def experiment(steps):
    """Maximize the separation of the two wiring classes at the final reading."""
    k = np.diff(steps, axis=1, prepend=0)
    m, n = k.shape
    # Endpoints are k times the reversed commands. Optimize 3 min - max.
    rows = np.r_[
        np.c_[-k, np.ones(m), np.zeros(m)],
        np.c_[k, np.zeros(m), -np.ones(m)],
    ]
    x = solve(np.r_[np.zeros(n), -3, 1], rows, np.zeros(2 * m), (-1, 1))
    u = np.rint(x[:-2][::-1] * 1000).astype(int).tolist()
    responses = k @ toeplitz(np.array(u) / 1000, np.r_[u[0] / 1000, np.zeros(n - 1)]).T
    end = responses[:, -1]
    threshold = round(float(end.max() + end.min()) * UNITS / 4)
    return u, threshold, responses


def readout(responses, target):
    """Minimize peak absolute discrepancy plus the worst possible reading error."""
    m, n = responses.shape
    x = np.c_[responses, np.ones(m)]
    rows = np.r_[
        np.c_[x, -np.ones(m), np.zeros((m, n))],
        np.c_[-x, -np.ones(m), np.zeros((m, n))],
        np.c_[np.eye(n), np.zeros((n, 2)), -np.eye(n)],
        np.c_[-np.eye(n), np.zeros((n, 2)), -np.eye(n)],
    ]
    w = solve(
        np.r_[np.zeros(n + 1), 1, np.full(n, TOL)],
        rows,
        np.r_[target, -target, np.zeros(2 * n)],
    )
    return np.rint(np.r_[w[n], w[:n]] * UNITS).astype(int).tolist()


def train(z):
    steps = extend(z, [HOLD, 2 * HOLD, 3 * HOLD, 4 * HOLD, *TIMES])
    require(np.max(abs(steps[:, :3] - z)) < 1e-8, "Bad trace reconstruction")
    u, threshold, v = experiment(steps[:, :4])
    weights = [readout(v, y) for y in steps[:, 4:].T]
    return dict(commands=u, threshold=threshold, times=list(TIMES), weights=weights)


def predict(model, readings, times):
    """Use the four noisy readings from one device. Times are in physical units."""
    y = np.asarray(readings, dtype=float)
    t = np.asarray(times, dtype=float)
    require(y.shape == (4,) and np.isfinite(y).all(), "Expected four observations")
    require(((0 <= t) & (t <= 2.4)).all(), "Outside the certified time interval")
    gain = float(y[-1] > model["threshold"] / UNITS)
    knots = np.array(model["weights"]) @ np.r_[gain, y] / UNITS
    return np.interp(t, np.array(model["times"]) / 1000, knots)


def response(model, readings, starts, levels, times):
    """Predict a fresh piecewise-constant command in the calibration mode."""
    start, u = np.asarray(starts, float), np.asarray(levels, float)
    require(
        start.ndim == 1
        and u.shape == start.shape
        and start.size
        and start[0] == 0
        and start[-1] <= 2.4
        and (np.diff(start) > 0).all(),
        "Expected ordered holds starting at zero",
    )
    jumps = np.diff(u, prepend=0)
    require(np.abs(jumps).sum() <= 1, "Command variation exceeds one")
    lag = np.asarray(times, float)[..., None] - start
    require((lag[..., 0] >= 0).all(), "Negative time")
    return predict(model, readings, np.maximum(lag, 0)) @ jumps


def main():
    z = traces(np.linspace(0.4, 6, 15), np.r_[0, np.linspace(1, 3.6, 9)])
    model = train(z)
    DEST.mkdir(exist_ok=True)
    write_csv(DEST / "references.csv", [dict(y1=a, y2=b, y3=c) for a, b, c in z])
    (DEST / "model.json").write_text(json.dumps(model, indent=2) + "\n")
    print(
        len(z),
        "short traces",
        len(TIMES),
        "knots",
        model["commands"],
        model["threshold"],
        model["weights"][-1],
    )


if __name__ == "__main__":
    main()
