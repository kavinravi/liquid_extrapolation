"""Population two-law lower bound from second moments over independent commands."""

import numpy as np

from aliasing import SHIFTS, controls, simulate
from scripts.compare import write_csv
from src.pilot import ROOT


def population(d, turns=1, horizon=24):
    if not np.isfinite(d).all() or np.any(np.asarray(d) < 0) or horizon < 1:
        raise ValueError("Expected finite, nonnegative durations and positive horizon")
    d = np.asarray(d, dtype=float)[..., None]
    base = np.exp(d * (-np.array([0.18, 0.38]) + 1j * np.array([0.55, 1.12])))
    other = base * np.exp((2j * np.pi) * np.remainder(turns * d, 1))

    def moment(a, b):
        alpha = (a * b.conj()).mean(-1)
        beta = ((1 - a) * (1 - b.conj())).mean(-1) / 3
        state = total = 0
        for _ in range(horizon):
            state = alpha * state + beta
            total = total + state
        return total.real / horizon

    dr = moment(base, base) + moment(other, other) - 2 * moment(base, other)
    if np.min(dr) < -1e-12:
        raise ArithmeticError("Invalid covariance")
    return np.sqrt(np.maximum(dr, 0) / 8)


def run():
    u, m, d = controls(192, 831_000_002 + 3 * 915611)
    times = np.arange(1 * 1024 - 32, 3 * 1024 + 1) / 1024
    one, many = population(times), population(times, 32)
    if not np.all(many[::32] == 0) or not np.all(one[32::1024] == 0):
        raise ArithmeticError("Grid discrepancy")
    rows = []
    for t, a, b in zip(times, one, many, strict=True):
        draw = None
        if t in SHIFTS.values():
            y, z = [simulate(u, m, d * 0 + t, branch)[1].double() for branch in (0, 1)]
            draw = float((y - z).square().mean().sqrt() / 2)
            print(t, a, b, draw)
        rows.append(dict(duration=t, extra_turn=a, extra_32_turns=b, empirical=draw))
    write_csv(ROOT / "results/sweeps/alias_population.csv", rows)


if __name__ == "__main__":
    run()
