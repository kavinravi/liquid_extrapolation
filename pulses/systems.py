"""Independent numerical plant for the two-pulse study."""

import numpy as np
from scipy.integrate import solve_ivp

from volume import reference

H, C = 1 / 8, 0.6
LAWS = {
    "linear": lambda r: 2 * r,
    "abs": lambda r: 2 * r + 6 * r * np.abs(r),
    "cubic": lambda r: 2 * r + 6 * r**3,
    "skew": lambda r: 3.2 * r + 0.4 * (1 - np.cos(3 * r)) + 0.25 * np.tanh(4 * r),
}


def solve(r, duration, field):
    def rhs(_, state):
        z, _ = state.reshape(2, -1)
        return np.concatenate((-field(z), z))

    s = solve_ivp(
        rhs,
        (0, duration),
        np.concatenate((r, np.zeros_like(r))),
        method="DOP853",
        rtol=2e-13,
        atol=2e-15,
    )
    if not s.success:
        raise ArithmeticError(s.message)
    end, total = s.y[:, -1].reshape(2, -1)
    return end, total / duration


def truth(x, law):
    if law != "skew":
        return reference(x, law)
    u, _, dt = x.astype(float, copy=False).transpose(2, 1, 0)
    v = np.empty_like(u)
    z = np.zeros(len(x))
    for i, (drive, t) in enumerate(zip(u, dt, strict=True)):
        if not (t == t[0]).all():
            raise ValueError("Common durations required")
        end, mean = solve(drive - z, t[0], LAWS[law])
        z = drive - end
        v[i] = 1 + C * (drive - mean)
    return v.T


def pulses(k, law):
    x = np.zeros((2 * k + 1, 2, 3))
    x[:, 0, 0] = np.linspace(-1, 1, 2 * k + 1)
    x[:, :, 1:] = [1, H]
    return truth(x, law)
