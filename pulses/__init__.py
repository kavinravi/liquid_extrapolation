"""Continuous scalar dynamics identified from two measured fluxes per drive amplitude."""

import numpy as np


def enforce(grid, values, slope):
    """Project to the known anchor and a minimum slope without increasing sup error."""
    shifted = values - slope * grid
    shifted = np.where(grid < 0, np.minimum(shifted, 0), np.maximum(shifted, 0))
    shifted[grid == 0] = 0
    return np.maximum.accumulate(shifted) + slope * grid


def identify(means, h, c, a, limit):
    """Return the uniform residual grid and its estimated field, F and q values."""
    if (
        means.ndim != 2
        or means.shape[1] != 2
        or len(means) < 5
        or len(means) % 2 == 0
        or not np.isfinite(means).all()
        or not (0 < c < 1 and h > 0 and 0 < a <= limit)
    ):
        raise ValueError("Invalid pulse calibration")
    r = np.linspace(-1, 1, len(means))
    m, upper = [-np.expm1(-h * v) / (h * v) for v in (limit, a)]
    first, second = ((means.astype(float) - 1) / c).T
    f = enforce(r, r - first, m)
    q = -np.interp(-second, f, r)
    d = np.gradient(f, r[1] - r[0], edge_order=2).clip(m, upper)
    g = enforce(r, q / (h * d), a)
    return r, g, f, q


def bounds(k, noise, h, c, a, limit, curvature, tau):
    """Uniform bounds from notes/two_pulse.md. There are 2k+1 calibration amplitudes."""
    if not (
        k >= 2
        and noise >= 0
        and h > 0
        and 0 < c < 1
        and 0 < a <= limit
        and curvature >= 0
        and tau > 0
    ):
        raise ValueError("Invalid bound parameters")
    delta, e = 1 / k, noise / c
    m, upper = [-np.expm1(-h * v) / (h * v) for v in (limit, a)]
    lip_q = curvature * h * np.exp(-a * h)
    lip_f = curvature * (-np.expm1(-a * h) - a * h * np.exp(-a * h)) / (h * a**2)
    e_q = (2 * e + lip_f * delta**2 / 8) / m
    residual = lip_q / 2 + h * upper * curvature / 2 + h * lip_f * limit
    field = curvature * delta**2 / 8 + (
        e_q + 5 / 3 * delta**2 * residual + 4 * h * limit * e / delta
    ) / (h * m)
    speed = c * field / a
    flux = min(2 + c, speed * (1 + c / 2 + 2 / tau) / (1 - c / 2))
    return field, speed, flux


class Piecewise:
    """Exact scalar flow with a learned piecewise-affine field on [-1,1]."""

    def __init__(self, values):
        if (
            values.ndim != 1
            or len(values) < 5
            or len(values) % 2 == 0
            or values[len(values) // 2] != 0
            or not np.isfinite(values).all()
            or np.min(np.diff(values)) <= 0
        ):
            raise ValueError("The field needs increasing values anchored at zero")
        k = len(values) // 2
        self.k = k
        p = np.stack((values[k:], -values[k::-1]))
        self.rate = np.diff(p) * k
        self.left = np.arange(k) / k
        self.offset = self.left - p[:, :-1] / self.rate
        dt = np.log(p[:, 2:] / p[:, 1:-1]) / self.rate[:, 1:]
        self.time = np.pad(dt.cumsum(1), ((0, 0), (2, 0)))
        # At zero the first cell is exponential, with time measured from the first positive knot.
        dp = 1 / (k * self.rate)
        dp[:, 1:] += self.offset[:, 1:] * dt
        self.mass = np.pad(dp.cumsum(1), ((0, 0), (1, 0)))

    def step(self, residual, dt):
        """Return final residual and its mean on this held interval."""
        r = np.abs(residual)
        if (r > 1 + 1e-12).any() or not (
            np.isfinite(r).all() and np.isfinite(dt).all() and np.all(dt > 0)
        ):
            raise ValueError("Invalid residual or time")
        side = (residual < 0).astype(int)
        i = np.minimum((self.k * r).astype(int), self.k - 1)
        d, b = self.offset[side, i], self.rate[side, i]
        anchor = np.maximum(i, 1) / self.k
        age = np.log(np.maximum((r - d) / (anchor - d), np.finfo(float).tiny)) / b
        initial = self.mass[side, i] + (r - self.left[i]) / b + d * age
        time = self.time[side, i] + age - dt
        j = np.where(
            side,
            np.searchsorted(self.time[1, 1:], time, side="right"),
            np.searchsorted(self.time[0, 1:], time, side="right"),
        )
        j = np.minimum(i, j)
        d, b = self.offset[side, j], self.rate[side, j]
        age = time - self.time[side, j]
        end = d + (np.maximum(j, 1) / self.k - d) * np.exp(b * age)
        final = self.mass[side, j] + (end - self.left[j]) / b + d * age
        sign = np.sign(residual)
        return sign * end, sign * (initial - final) / dt


class Quadratic:
    """A held drive follows a quadratic matching the calibrated endpoint and mean."""

    def __init__(self, r, f, q, h):
        self.r, self.f, self.q, self.h = r, f, q, h

    def step(self, residual, dt):
        ratio = dt / self.h
        q = np.interp(residual, self.r, self.q)
        theta = 6 * (residual - np.interp(residual, self.r, self.f) - q / 2)
        return (
            residual - ratio * (q + (1 - ratio) * theta),
            residual - ratio * (q / 2 + (0.5 - ratio / 3) * theta),
        )


def speeds(model, x, c):
    u, _, dt = x.astype(float, copy=False).transpose(2, 1, 0)
    v = np.empty_like(u)
    z = np.zeros(u.shape[1])
    for i, (drive, t) in enumerate(zip(u, dt, strict=True)):
        end, mean = model.step(drive - z, t)
        z = drive - end
        v[i] = 1 + c * (drive - mean)
    if not np.isfinite(v).all() or (v <= 0).any():
        raise ValueError("Invalid speed")
    return v.T
