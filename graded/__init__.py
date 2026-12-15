"""Calibration of a scalar clock via two piecewise quadratic response curves."""

import numpy as np
from numpy.polynomial.legendre import leggauss


def amplitudes(panels, *, graded=True):
    if not isinstance(panels, int) or panels < 1:
        raise ValueError("Expected a positive number of panels on either side")
    edge = np.linspace(0, 1, panels + 1) ** (1.5 if graded else 1)
    p = np.empty(2 * panels + 1)
    p[::2], p[1::2] = edge, (edge[:-1] + edge[1:]) / 2
    return np.r_[-p[:0:-1], p]


def quadratic(values):
    n = len(values) // 2
    y = np.stack((values[n:], -values[n::-1]))
    left = y[:, :-1:2]
    midpoint, right = y[:, 1::2] - left, y[:, 2::2] - left
    a, b = 4 * midpoint - right, 2 * right - 4 * midpoint
    if not (np.minimum(a, a + 2 * b) > 0).all():
        raise ValueError("Nonmonotone response panel")
    return np.stack((left, a, b), -1)


def section(boundaries, side, v):
    indices = [np.searchsorted(row[1:-1], v, side="right") for row in boundaries]
    return np.where(side, indices[1], indices[0])


class Clock:
    def __init__(self, means, h, c, *, graded=True, order=16):
        means = np.asarray(means, dtype=np.float64)
        if (
            means.ndim != 2
            or means.shape[1] != 2
            or len(means) % 4 != 1
            or not np.isfinite(means).all()
            or not (0 < c < 1 and np.isfinite(h) and h > 0)
        ):
            raise ValueError("Invalid two-pulse table")
        self.h = h
        self.knots = r = amplitudes(len(means) // 4, graded=graded)
        self.edge = r[len(r) // 2 :: 2]
        self.width = np.diff(self.edge)
        first, second = ((means - 1) / c).T
        first[len(r) // 2] = second[len(r) // 2] = 0
        self.f = quadratic(r - first)
        y = -second
        side = (y < 0).astype(int)
        f_end = np.column_stack((self.f[..., 0], self.f[:, -1].sum(-1)))
        v = np.minimum(abs(y), f_end[side, -1])
        i = section(f_end, side, v)
        base, a, b = self.f[side, i].T
        t = 2 * (v - base) / (a + np.sqrt(a * a + 4 * b * (v - base)))
        self.q = quadratic(-np.sign(y) * (self.edge[i] + self.width[i] * t))
        nodes, weights = leggauss(order)
        self.nodes, self.weights = (nodes + 1) / 2, weights / 2
        idx = np.indices(self.f.shape[:2])
        time, area = self.integral(*idx, np.ones_like(idx[0]))
        # The singular logarithm on the first panel uses its right endpoint as time zero.
        self.times = np.column_stack((-time[:, 0], np.zeros(2), time[:, 1:].cumsum(1)))
        self.areas = np.column_stack((np.zeros(2), area.cumsum(1)))

    def integral(self, side, i, t):
        """Both regular primitives on [0,t] in local panel coordinates."""
        _, a, b = np.moveaxis(self.f[side, i], -1, 0)[..., None]
        p, u, v = np.moveaxis(self.q[side, i], -1, 0)[..., None]
        x = t[..., None] * self.nodes
        first = (i == 0)[..., None]
        q = np.where(first, u + v * x, p + x * (u + v * x))
        area = self.h * (a + 2 * b * x) / q
        # Subtract h*a/(u*x) analytically on the first panel before quadrature.
        time = np.where(first, self.h * (2 * b - a * v / u) / q, area)
        area = area * np.where(
            first, self.width[i, None], self.edge[i, None] + x * self.width[i, None]
        )
        return t * (time @ self.weights), t * (area @ self.weights)

    def position(self, residual):
        magnitude = np.abs(residual)
        if not np.isfinite(magnitude).all() or (magnitude > 1 + 1e-12).any():
            raise ValueError("Residual outside the calibrated range")
        side = (residual < 0).astype(int)
        i = np.searchsorted(self.edge[1:-1], magnitude, side="right")
        return side, i, (magnitude - self.edge[i]) / self.width[i]

    def field(self, residual):
        side, i, t = self.position(np.asarray(residual))
        _, a, b = np.moveaxis(self.f[side, i], -1, 0)
        p, u, v = np.moveaxis(self.q[side, i], -1, 0)
        q = p + t * (u + v * t)
        return np.sign(residual) * self.width[i] * q / (self.h * (a + 2 * b * t))

    def step(self, residual, dt):
        """Solve the monotone time equation with Newton steps in a known panel."""
        r, dt = np.broadcast_arrays(np.asarray(residual, dtype=float), dt)
        if not (np.isfinite(dt).all() and (dt >= 0).all()):
            raise ValueError("Invalid duration")
        side, i, t = self.position(r)
        time, area = self.integral(side, i, t)
        before = self.areas[side, i] + area
        singular = self.h * self.f[side, 0, 1] / self.q[side, 0, 1]
        target = self.times[side, i] + time - dt
        target += np.where(i == 0, singular * np.log(np.maximum(t, np.finfo(float).tiny)), 0)
        j = np.minimum(i, section(self.times, side, target))
        first = j == 0
        _, a, b = np.moveaxis(self.f[side, j], -1, 0)
        p, u, v = np.moveaxis(self.q[side, j], -1, 0)
        goal = target - self.times[side, j]
        length = self.times[side, j + 1] - self.times[side, j]
        z = np.where(first, target / singular, goal / np.where(first, 1, length))
        for trial in range(12):
            x = np.where(first, np.exp(np.minimum(z, 0)), z.clip(0, 1))
            time, area = self.integral(side, j, x)
            error = time + np.where(first, z * singular, 0) - goal
            if np.all(abs(error) < 2e-14 * (1 + abs(goal))):
                break
            q = np.where(first, u + v * x, p + x * (u + v * x))
            z = z - error * q / (self.h * (a + 2 * b * x))
            z = np.where(first, np.minimum(z, 0), z.clip(0, 1))
        else:
            raise ArithmeticError("Panel time inversion did not converge")
        end = np.sign(r) * (self.edge[j] + self.width[j] * x)
        mean = np.sign(r) * (before - self.areas[side, j] - area) / np.where(dt == 0, 1, dt)
        return np.where(dt == 0, r, end), np.where(dt == 0, r, mean)
