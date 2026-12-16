"""Check the exact known-parameter binary design formulas on the realized noisy draws."""

import csv
import math
from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import j0, ndtr

from harness.storage import require
from scripts.compare import write_csv
from scripts.readout_noisy import NOISE, SIZE, RHO, designs, law
from scripts.readout_noisy_replication import NAME, SEEDS
from scripts.sweep_summary import OUT


def expected_kl(a, k, rho, b, m):
    amplitude = a * b * np.sinc(k * b)
    return (SIZE * rho**2 + m * (1 - j0(2 * np.pi * amplitude) ** 2)) / (2 * NOISE**2)


@lru_cache(maxsize=4)
def nodes(n):
    z, w = leggauss(n)
    x = 5 * (z + 1)
    return x, 5 * w * np.sqrt(2 / np.pi) * np.exp(-x * x / 2)


def risk(S, n=128):
    """Mean sign squared error, integrating only the test-independent standard normal."""
    x, w = nodes(n)
    S = np.asarray(S)
    require(np.all(S >= 0), "Negative information")
    u = np.exp(-np.sqrt(S)[..., None] * x)
    return np.exp(-S / 2) * ((2 * u / (1 + u * u)) @ w)


def check(folder, seeds):
    rows = []
    panel = {(rho, b, m) for rho in RHO for b, m in designs()}
    for seed in seeds:
        params = law(seed, 0.0, True, 1)
        k = params[0][1, 1]
        a = np.linalg.norm(params[1][1, 0])
        with (folder / str(seed) / "pairs.csv").open() as stream:
            actual = [r for r in csv.DictReader(stream) if r["binary"] == "True"]
        cases = set()
        for r in actual:
            b, m, rho = float(r["duration"]), int(r["count"]), float(r["rho"])
            cases.add((rho, b, m))
            empirical = float(r["kl"])
            expected = expected_kl(a, k, rho, b, m)
            rows.append(
                dict(
                    seed=seed,
                    rho=rho,
                    duration=b,
                    count=m,
                    budget=b * b * m,
                    empirical=empirical,
                    expected=expected,
                    conditional_wrong=float(r["sign_risk"]),
                    jensen_wrong=ndtr(-np.sqrt(expected / 2)),
                    gap=float(r["gap"]),
                )
            )
        require(cases == panel and len(panel) == len(actual), "Different designs")
    S = np.array([[r["empirical"] / 2, r["expected"] / 2] for r in rows])
    values = risk(S)
    np.testing.assert_allclose(values, risk(S, 80), rtol=0, atol=3e-12)
    for q, (test, bound) in zip(rows, values, strict=True):
        q.update(conditional_speed=test, jensen_speed=bound, conditional_mse=test * q["gap"])
    return rows


if __name__ == "__main__":
    root = OUT / NAME
    rows = check(root, SEEDS)
    write_csv(root / "allocation.csv", rows)
    for m in (4, 64, 1024):
        sample = [r for r in rows if r["rho"] == 0 and r["budget"] == 1 and r["count"] == m]
        require(len(sample) == len(SEEDS), "Missing unit budget")
        print(
            m,
            *[
                math.fsum(r[k] for r in sample) / len(sample)
                for k in (
                    "empirical",
                    "expected",
                    "conditional_wrong",
                    "conditional_speed",
                    "conditional_mse",
                )
            ],
        )
