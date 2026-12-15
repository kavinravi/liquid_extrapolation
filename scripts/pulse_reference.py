"""Infer the damped switch from the first three training positions per path."""

import numpy as np


def identify(x, y):
    u = x[:, :3, 0].double().numpy()
    modes = x[:, 1:3, 1].numpy()
    if not np.isin(modes, [0, 1]).all() or not np.isfinite(u).all():
        raise ValueError("Invalid commands")
    q3 = y[:, 2, 0].double().numpy()
    coeff = np.zeros((2, 2, 4))
    counts = np.zeros((2, 2), int)
    for i, j in np.ndindex(2, 2):
        pick = (modes[:, 0] == i) & (modes[:, 1] == j) & (np.abs(u[:, 0]) >= 0.2)
        z = u[pick, 2] - q3[pick]
        if not np.isfinite(z).all() or np.any(z == 0):
            raise ArithmeticError("Invalid third response")
        a, b = u[pick, :2].T ** 2
        h = np.stack([np.ones_like(a), a, b, a * b], axis=1)
        params, _, rank, _ = np.linalg.lstsq(h, (u[pick, 0] / z) ** 2, rcond=None)
        if rank < 4 or params[0] <= 0:
            raise ArithmeticError("Insufficient data for the structured fit")
        coeff[i, j] = params
        counts[i, j] = len(z)
    gain = coeff[:, :, 0] ** (-0.5)
    d, g = np.trace(gain) / 2, gain[1, 0]
    scales = (g / d) ** np.array([-0.5, 0.5])
    eta = max(0.0, float((coeff[..., 2] / coeff[..., 0] / scales).mean()))
    return (float(d), float(g), eta), coeff, counts
