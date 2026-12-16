"""Calibration when the actuator accepts only a grid of control orientations."""

import numpy as np

from harness.storage import require
from scripts import mixing_design as d

PILOT = "mixing_grid"
SEEDS = tuple(range(59401, 59465))
BITS = (2, 3, 4, 6, 8, 12, 16, 20, 24, 28, 32)
POLICIES = (
    "adaptive",
    "spread",
    "reset",
    "prefix",
    *(f"{m}{b}" for b in BITS for m in ("track", "snap")),
)
CONDITIONS = tuple((n, 16, p) for n in (4096, 32768) for p in POLICIES)


def snap(v, bits):
    require(2 <= bits <= 32, "Unsupported grid")
    h = 2 * np.pi / (2**bits)
    return np.rint(v / h) * h


def command(estimate, length, policy):
    """Simulate at the estimate before sending the four complete lists."""
    require(length > 0 and policy in POLICIES[2:], "Invalid grid experiment")
    prefix = policy == "prefix" and length > 2
    fixed = policy in ("reset", "prefix")
    bits = 2 if fixed else int(policy[4:] if policy.startswith("snap") else policy[5:])
    x = np.zeros((4, length, 12))
    row = np.arange(4)
    channel = row % 2
    z = x[:, 0, :2].copy()
    target = snap(estimate, bits) - estimate
    if policy == "reset":
        z[:] = target.reshape(2, 2).T[channel]
        x[:, 0, :2] = z
    for t in range(length):
        j = np.full(4, t) if prefix and t < 2 else (row // 2 + t) % 2
        i = 1 - j
        k = 2 * i + channel
        angle = z[row, i] + estimate[k]
        if prefix and t < 2:
            # Signed amplitude implements either of the two opposing axial controls.
            eta = snap(angle - np.pi / 2, 2)
            amp = target[2 * j + channel] / np.sin(angle - eta)
            require(np.max(abs(amp)) <= np.pi / (2 * np.sqrt(2)) + 1e-14, "Prefix too large")
        else:
            center = (
                estimate[k] if prefix or policy == "reset" or policy.startswith("snap") else angle
            )
            eta = snap(center, bits)
            amp = d.AMP
        u = amp * np.cos(eta)
        v = -amp * np.sin(eta)
        x[row, t, 2 + k] = 1
        x[:, t, 6] = u
        x[:, t, 7] = v
        z[row, j] += u * np.sin(angle) + v * np.cos(angle)
    x[row, -1, 8 + j] = 1
    x[:, -1, 10] = -np.pi / 2 - snap(z[row, j], 2)
    x[..., 11] = 1
    return x


def learn(true, noise, cap, policy, seed):
    if policy in ("adaptive", "spread"):
        return d.estimate(true, noise, cap, policy, seed)
    coarse, sizes = d.allocation(len(noise), cap)
    end = 8 * coarse
    v, gram, y = d.calibration(true, noise[:end].reshape(coarse, 2, 4))
    arrays = dict(coarse=y, initial=v, gram0=gram)
    for t, size in enumerate(sizes, 1):
        x = command(v, t, policy)
        g = d.mixing.observe(x, true)
        measured = (g + noise[end : end + 4 * size].reshape(size, 4)).ravel()
        v, gram, trace = d.update(v, gram, x, measured)
        end += 4 * size
        arrays.update(
            {
                f"{k}_{t}": a
                for k, a in dict(
                    commands=x, labels=measured, clean=g, estimate=v, gram=gram, **trace
                ).items()
            }
        )
    require(end == len(noise), "Wrong grid label count")
    return v, d.mixing.NOISE**2 * np.linalg.inv(gram), arrays


if __name__ == "__main__":
    from scripts.mixing_controls import launch

    launch(PILOT, 59391, SEEDS, CONDITIONS, learn)
