"""Endpoint-only references for the Coupled Electric Drives timing test."""

import numpy as np
from scipy.optimize import least_squares

from ced import TRAIN, estimation
from scripts.balancing import error


def design(u, taps):
    if u.ndim != 2 or taps <= 0:
        raise ValueError("Expected a matrix of command paths and positive filter length")
    return np.lib.stride_tricks.sliding_window_view(
        np.pad(u, ((0, 0), (taps - 1, 0))), taps, axis=1
    )[..., ::-1]


def step(t, parameters):
    """Step response of a real pole cascaded with an underdamped pair."""
    gain, r, b, w = parameters
    a = -(b * b + w * w) / ((b - r) ** 2 + w * w)
    c = -1 - a
    d = (r * a + b * c) / w
    return gain * (
        1 + a * np.exp(-r * t) + np.exp(-b * t) * (c * np.cos(w * t) + d * np.sin(w * t))
    )


def physical(lags, parameters, fractions):
    t = np.arange(lags.shape[-1])[:, None] + np.asarray(fractions)
    taps = np.diff(step(t, parameters), axis=0, prepend=0.0)
    return lags @ taps


def fit(u, y):
    if (
        u.shape != y.shape
        or u.shape != (5, TRAIN)
        or not (np.isfinite(y).all() and np.isfinite(u).all())
    ):
        raise ValueError("Use only the 250 observed coarse labels")
    h = design(u, 12).reshape(-1, 12)
    target = y.ravel()
    data = design(u, TRAIN).reshape(-1, TRAIN)
    params = {
        "mean": np.array([y.mean()]),
        "linear": np.linalg.lstsq(np.column_stack((np.ones(len(h)), h)), target, rcond=None)[0],
    }
    fits, history = [], {}

    def optimize(kind, starts, response, bounds):
        best = np.inf
        for i, x0 in enumerate(starts):
            trace = []

            def residual(x):
                pred = np.abs(response(x))
                trace.append(np.r_[x, error(pred - target)])
                return pred - target

            res = least_squares(residual, x0, bounds=bounds, max_nfev=500)
            key = f"{kind}_{i}"
            history[key] = np.stack(trace)
            rmse = error(res.fun)
            if rmse is None:
                raise ArithmeticError("Invalid fit")
            fits.append(
                dict(
                    method=kind,
                    start=i,
                    rmse=rmse,
                    success=res.success,
                    status=res.status,
                    nfev=res.nfev,
                    evaluations=len(trace),
                )
            )
            history[key + "_params"] = res.x
            if res.success and rmse < best:
                params[kind] = res.x
                best = rmse
        if not np.isfinite(best):
            raise ArithmeticError(f"No successful fit of {kind}")

    rng = np.random.default_rng(6539)
    starts = [*np.eye(12), *rng.normal(0, 0.3, (12, 12))]
    optimize("rectified", starts, lambda a: h @ a, (-np.inf, np.inf))
    settings = [
        [1, r, b, w] for r in (0.5, 1.5, 3) for b in (0.1, 0.4, 0.8) for w in (0.5, 1.5, 2.5)
    ]
    optimize(
        "physical",
        settings,
        lambda a: physical(data, a, [1])[:, 0],
        ([0, 0.005, 0.005, 0.02], [10, 10, 10, np.pi]),
    )
    return params, fits, history


def training_fit():
    x, y = estimation()
    return fit(2 * x[:, :TRAIN, 0].double().numpy(), y[:, :TRAIN, 0].double().numpy())


def predict(name, params, u):
    if name == "linear":
        return params[0] + design(u, len(params) - 1) @ params[1:]
    if name == "rectified":
        return design(u, len(params)) @ params
    if name == "mean":
        return np.full_like(u, params[0])
    if name == "physical":
        return physical(design(u, u.shape[1]), params, [1])[..., 0]
    raise ValueError(name)
