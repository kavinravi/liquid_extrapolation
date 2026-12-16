"""Compute population command coefficients independently of the finite training fit."""

import numpy as np
from scipy.linalg import expm

from harness.storage import require
from observables import rates
from plants import coefficients
from scripts.compare import write_csv
from scripts.response_contrasts import predictions
from scripts.response_rule import LAGS, choose
from scripts.sweep_summary import OUT


def mean_transition(f):
    """Average a constant generator over the continuous uniform training interval."""
    return np.linalg.solve(f, (expm(0.325 * f) - expm(0.175 * f)) / 0.15)


def impulse(task, seed):
    family, law, view = task.split("_")
    require(
        family in ("schedule", "responsecurve")
        and law in ("lag", "chain", "spring", "exchange"),
        "Expected a linear system",
    )
    if law == "chain":
        k = np.random.default_rng([89502, seed]).uniform(2, 4)
        m = mean_transition(k * (np.eye(3, k=-1) - np.eye(3)))
        e = np.ones(3)
        c = np.array(
            dict(
                first=[1, 0, 0],
                second=[0, 1, 0],
                third=[0, 0, 1],
                average=[0.5, 0, 0.5],
                difference=[0, 1, -1],
                reset=[0, 1, 0],
            )[view]
        )
        reset = np.outer(e, c) if view == "reset" else np.eye(3)
    else:
        e, c, reset = np.ones(2), np.array([1.0, 0.0]), np.eye(2)
        a, b = coefficients(law, seed) if family == "schedule" else rates(seed)
        if law == "spring":
            m = mean_transition(a * np.array([[0.0, 1.0], [-1.0, -2 * b]]))
            e = c
        elif law == "exchange":
            m = (
                sum(
                    mean_transition(np.array([[-b, b], [b / 2, -a * f - b / 2]]))
                    for f in (0.35, 1.65)
                )
                / 2
            )
        else:
            m = mean_transition(np.array([[-b, b], [0.0, -a]]))
            d = {
                "direct": 0,
                "hidden": 1,
                "keep75": 0.75,
                "keep85": 0.85,
                "keep95": 0.95,
                "keep100": 1,
                "half": 1,
                "reset100": 1,
            }[view]
            c = np.array([d, 1 - d])
            q = {"half": 0.5, "reset100": 0}.get(view, 1)
            reset = q * reset + (1 - q) * np.outer(e, c)
    z = e - m @ e
    result = []
    for _ in range(LAGS):
        result.append(c @ z)
        z = m @ reset @ z
    return np.array(result)


def main():
    result = []
    for (task, seed), r in predictions().items():
        if "_valve_" in task:
            continue
        h = impulse(task, seed)
        fit = np.array([float(r[f"h{i}"]) for i in range(LAGS)])
        result.append(
            dict(
                task=task,
                seed=seed,
                fit=r["choice"],
                population=choose(h),
                max_error=max(abs(fit - h)),
                ratio=h[1] / h[0],
                fit_ratio=fit[1] / fit[0],
                **{f"h{i}": v for i, v in enumerate(h)},
            )
        )
    require(len(result) == 512, "Unexpected linear panel")
    write_csv(OUT / "response_identity.csv", result)
    print(
        len(result),
        "linear cases,",
        sum(r["fit"] == r["population"] for r in result),
        "matching choices",
    )


if __name__ == "__main__":
    main()
