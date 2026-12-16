"""Separate commanded angles from unknown execution errors in the calibration study."""

import numpy as np

from harness.storage import require
from scripts import mixing_design as d

PILOT = "mixing_jitter"
SEEDS = tuple(range(59501, 59565))
LEVELS = (2, 4, 6, 8)
CAPS = (8, 16, 32, 64)
N = 32768
LIMIT = 0.45
CONDITIONS = (
    (N, 16, "exact"),
    *(
        (N, cap, f"{method}{power}")
        for power in LEVELS
        for cap in CAPS
        for method in (
            ("repeat", "stop", "naive", "discount", "spread") if cap == 16 else ("repeat", "stop")
        )
    ),
)


def variance(k, h):
    """Squared norm of the actuator-to-answer Jacobian at the centered noiseless path."""
    prev, now = 0, 1
    total = 0
    for _ in range(h):
        total += now**2
        prev, now = now, d.AMP * now + prev
    return 2 * d.AMP**2 * (k * now**2 + total)


def schedule(t, tau, method):
    require(t >= 1 and tau >= 0, "Invalid jitter design")
    if method in ("naive", "discount", "spread"):
        return 1, t - 1
    require(method in ("repeat", "stop"), "Unknown jitter design")
    for h in range(t - 1, -1, -1):
        k = t - h if method == "repeat" else 1
        if variance(k, h) * tau**2 <= LIMIT**2:
            return k, h
    raise ValueError("No feasible amplification")


def calibration(measured):
    unit = np.arcsin(np.clip(measured.mean(0) / np.sqrt(2), -np.sin(1), np.sin(1)))
    v = np.arctan2(*unit)
    c, s = np.cos(v), np.sin(v)
    g = 2 * len(measured) * ((np.cos(s) * c) ** 2 + (np.cos(c) * s) ** 2)
    return v, np.diag(g)


def actuate(x, true, k, angles):
    """The first command is k identical requests, each with a fresh angular error."""
    n = len(angles)
    require(
        x.shape[1] + k - 1 <= angles.shape[1] and len(x) in (4, n) and n % 4 == 0,
        "Incorrect actuator tape",
    )
    row = np.arange(n)
    paths = row % len(x)
    z = np.zeros((n, 2))
    for t, token in enumerate(x.transpose(1, 0, 2)):
        kind = token[:, 2:6].argmax(1)[paths]
        i = kind // 2
        a = z[row, i] + true[kind]
        u, v = token[paths, 6:8].T
        if t == 0:
            b = a[:, None] + angles[:, :k]
            shift = u * np.sin(b).sum(1) + v * np.cos(b).sum(1)
        else:
            b = a + angles[:, t + k - 1]
            shift = u * np.sin(b) + v * np.cos(b)
        z[row, 1 - i] += shift
    query = x[paths, -1, 8:10].argmax(1)
    return np.sqrt(2) * np.cos(z[row, query] + x[paths, -1, 10])


def learn(true, noise, cap, policy, seed):
    if policy == "exact":
        return d.estimate(true, noise, cap, "adaptive", seed)
    method, tau = policy[:-1], 10.0 ** -int(policy[-1])
    coarse, sizes = d.allocation(len(noise), cap)
    end = 8 * coarse
    tape = np.random.default_rng([59473, seed]).standard_normal((len(noise), max(CAPS)))
    phase = true + tape[:end, 0].reshape(coarse, 2, 4) * tau
    clean = np.sqrt(2) * np.sin(np.stack((np.sin(phase[:, 0]), np.cos(phase[:, 1])), 1))
    y = clean + noise[:end].reshape(coarse, 2, 4)
    v, gram = calibration(y)
    arrays = dict(coarse=y, initial=v, gram0=gram)
    if (len(noise), cap, policy) == CONDITIONS[1]:
        arrays["standard_jitter"] = tape
    stages = []
    for t, size in enumerate(sizes, 1):
        k, h = schedule(t, tau, method)
        if method == "spread":
            centers = np.random.default_rng([59213, seed, t]).uniform(-np.pi, np.pi, (size, 4))
        else:
            centers = v[None]
        x = d.command(centers, 1 + h)
        observations = slice(end, end + 4 * size)
        g = actuate(x, true, k, tape[observations, : k + h] * tau)
        measured = g + noise[observations]
        # The solver sees nominal requests only. Repeating a held command adds displacements.
        x[:, 0, 6:8] *= k
        inflation = 1.0
        if method not in ("spread", "naive"):
            inflation += tau**2 * variance(k, h) / d.mixing.NOISE**2
        v, gram, trace = d.update(v, gram * inflation, x, measured)
        gram /= inflation
        stages.append((t, size, k, h, inflation))
        arrays.update(
            {
                f"{a}_{t}": z
                for a, z in dict(
                    centers=centers, labels=measured, sensed=g, estimate=v, gram=gram, **trace
                ).items()
            }
        )
        end += 4 * size
    require(end == len(noise), "Unequal label counts")
    return v, d.mixing.NOISE**2 * np.linalg.inv(gram), dict(stages=np.asarray(stages), **arrays)


if __name__ == "__main__":
    from scripts.mixing_controls import launch

    launch(PILOT, 59491, SEEDS, CONDITIONS, learn)
