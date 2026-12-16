"""Staged phase estimation with the same label counts and noise across policies."""

import numpy as np

import mixing
from harness.storage import require
from scripts import mixing_fit as fit

AMP = 3.0
POLICIES = ("fixed", "spread", "once", "adaptive")


def allocation(n, cap):
    require(n % 128 == 0 and cap >= 1 and n >= 128 * cap, "Insufficient label budget")
    coarse = n // 128
    inner = 7 * n // 64 // max(1, cap - 1)
    final = (n - 8 * coarse) // 4 - (cap - 1) * inner
    return coarse, [inner] * (cap - 1) + [final]


def calibration(theta, noise):
    y = np.sqrt(2) * np.sin(np.stack([np.sin(theta), np.cos(theta)]))[None] + noise
    units = np.arcsin(np.clip(y.mean(0) / np.sqrt(2), -np.sin(1), np.sin(1)))
    estimate = np.arctan2(*units)
    c, s = np.cos(estimate), np.sin(estimate)
    gram = np.diag(2 * len(y) * ((np.cos(s) * c) ** 2 + (np.cos(c) * s) ** 2))
    return estimate, gram, y


def command(centers, length):
    """The two directions per channel share a center. Move axis zero or one first."""
    x = np.zeros((len(centers), 4, length, 12))
    row = np.arange(4)
    uv = AMP * np.stack((np.cos(centers), -np.sin(centers)), -1)
    for t in range(length):
        moving = (row // 2 + t) % 2
        k = 2 * (1 - moving) + row % 2
        x[:, row, t, 2 + k] = 1
        x[:, :, t, 6:8] = uv[:, k]
    x[:, row, -1, 8 + moving] = 1
    x[:, :, -1, 10] = -np.pi / 2
    x[..., 11] = 1
    return x.reshape(-1, length, 12)


def update(theta, gram, x, measured):
    repeats = len(measured) // len(x)
    label = measured.reshape(repeats, len(x)).mean(0)

    def cost(v):
        loss, grad, g = fit.objective(x, label, v)
        error = v - theta
        return (
            repeats * loss + error @ gram @ error,
            repeats * grad + gram @ error,
            repeats * g + gram,
        )

    return fit.solve(cost, theta, steps=5)


def estimate(true, noise, cap, policy, seed):
    require(policy in POLICIES, "Unknown policy")
    coarse, sizes = allocation(len(noise), cap)
    end = 8 * coarse
    v, gram, y = calibration(true, noise[:end].reshape(coarse, 2, 4))
    start = v.copy()
    arrays = dict(coarse=y, initial=v, gram0=gram)
    for t, size in enumerate(sizes, 1):
        if policy == "spread":
            centers = np.random.default_rng([59213, seed, t]).uniform(-np.pi, np.pi, (size, 4))
        elif policy == "fixed":
            centers = np.zeros((1, 4))
        else:
            centers = (v if policy == "adaptive" else start)[None]
        x = command(centers, t)
        g = mixing.observe(x, true)
        errors = noise[end : end + 4 * size]
        measured = (g.reshape(-1, 4) + errors.reshape(size, 4)).ravel()
        v, gram, trace = update(v, gram, x, measured)
        arrays.update(
            {
                f"{k}_{t}": a
                for k, a in dict(
                    centers=centers, labels=measured, clean=g, estimate=v, gram=gram, **trace
                ).items()
            }
        )
        end += 4 * size
    require(end == len(noise), "Unequal label budgets")
    return v, mixing.NOISE**2 * np.linalg.inv(gram), arrays
