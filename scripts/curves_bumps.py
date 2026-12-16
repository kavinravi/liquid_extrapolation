"""Unit-speed hard instances for the unknown velocity law lower bound."""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

TAU = 2 * np.pi


def bump(t):
    s = np.sin(t / 2)
    safe = np.maximum(s * s, 1e-32)
    value = np.exp(-1 / safe)
    return value, value * s * np.cos(t / 2) / safe**2


class Profile:
    """Compute the periodic speed correction once. The hidden angles do not affect it."""

    def __init__(self, cells, order=2, scale=1.0, grid=2048):
        if not (
            isinstance(cells, int)
            and cells >= 8
            and isinstance(order, int)
            and order >= 2
            and 0 < scale <= 1
            and grid >= 512
            and grid % 2 == 0
        ):
            raise ValueError("Expected at least eight cells and smoothness at least two")
        self.cells = cells
        self.epsilon = scale / cells**order
        delta = self.epsilon * cells
        t = TAU * np.arange(grid) / grid
        b, d = bump(t)

        def relative(u):
            # Rationalize beta' - 1 before removing its small factor delta**2.
            offset = d**2 / (1 - (b / (cells * u)) ** 2)
            a = np.sqrt(1 - (delta * u) ** 2)
            return (u**2 - offset) / (a * (np.sqrt(1 - delta**2 * offset) + a))

        self.u = brentq(lambda u: relative(u).mean(), 0.1, 0.3, xtol=1e-15)
        self.tau = delta * self.u
        self.a = np.sqrt(1 - self.tau**2)
        spectrum = np.fft.rfft(relative(self.u))
        spectrum[0] = spectrum[-1] = 0
        spectrum[1:] /= 1j * np.arange(1, len(spectrum))
        antiderivative = np.fft.irfft(spectrum)
        values = (antiderivative - antiderivative[0]) * (delta**2 / cells)
        self.correction = CubicSpline(np.r_[t, TAU], np.r_[values, 0.0], bc_type="periodic")

    def field(self, x, omega, derivative=False):
        if omega.shape != (self.cells,):
            raise ValueError("One direction per cell required")
        y = np.asarray(x) % TAU
        j = np.minimum((y * self.cells / TAU).astype(int), self.cells - 1)
        t = y * self.cells - TAU * j
        phase = y + self.correction(t)
        b, d = bump(t)
        b *= self.epsilon
        c = np.sqrt(self.tau**2 - b**2)
        angle = omega[j]
        a = self.a
        if derivative:
            db = (self.epsilon * self.cells) * d
            a = np.sqrt(1 - (db * self.tau / c) ** 2)
            c = -b * db / c
            b = db
            phase += np.pi / 2
        return np.stack(
            (a * np.sin(phase), a * np.cos(phase), b * np.cos(angle), b * np.sin(angle), c), axis=-1
        )
