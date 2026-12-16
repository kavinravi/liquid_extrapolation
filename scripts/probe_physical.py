"""Per-reference physical fits from the same short readings as the neural teachers."""

from itertools import product
from functools import cache
import json

import numpy as np
from scipy.optimize import least_squares

from harness.storage import require
from plants import advance
from probes import observations
from scripts.check_curve import SPANS
from scripts.compare import write_csv
from scripts.probe_bounds import NAME, bound, WEIGHTS, COMMANDS, design
from scripts.sweep_summary import OUT
from src.pilot import ROOT

BOXES = {"wide": ((0.05, 0.05), (20.0, 20.0)), "family": ((0.4, 1.0), (6.0, 3.6))}


def response(t, a, b):
    x, y = advance("lag", 0, 0, 1, 0, t, a, b)
    return np.where(b, x, y)


@cache
def prior(box, times):
    lo, hi = BOXES[box]
    a, b = np.meshgrid(
        np.geomspace(lo[0], hi[0], 17), np.r_[0, np.geomspace(lo[1], hi[1], 17)]
    )
    values = response(np.array(times), a.reshape(-1, 1), b.reshape(-1, 1))
    return a.ravel(), b.ravel(), values


def fit(durations, obs, box):
    """For each channel refine one pole and a cascade and take the smaller residual."""
    t = (np.asarray(durations)[:, None] * np.arange(1, 4)).ravel()
    z = obs.reshape(len(t), -1)
    grid_a, grid_b, x = prior(box, tuple(t))
    params = []
    for y in z.T:
        distance = np.sum((x - y) ** 2, axis=1)
        models = []
        for j in (1, 2):
            k = int(np.argmin(np.where((grid_b == 0) == (j == 1), distance, np.inf)))
            initial = [grid_a[k], grid_b[k]][:j]
            result = least_squares(
                lambda v: response(t, v[0], v[1] if j == 2 else 0) - y,
                initial,
                bounds=[np.array(r[:j]) for r in BOXES[box]],
                gtol=1e-12,
                ftol=1e-12,
                xtol=1e-12,
                max_nfev=500,
            )
            require(
                result.success and np.isfinite(result.x).all(), "Unconverged filter"
            )
            models.append(
                (
                    float(np.mean(result.fun**2)),
                    result.x[0],
                    result.x[1] if j == 2 else 0,
                    result.nfev,
                )
            )
        params.append(models)
    return np.asarray(params)


def chosen(params):
    err = params[:, :, 0]
    return params[np.arange(len(params)), err.argmin(1)]


def rule(params):
    _, a, b, _ = chosen(params).T
    h = response(np.array([*SPANS, 2400]) / 1000, a[:, None], b[:, None])
    learned = design(h[:, :4], h[:, 4])
    check = bound(
        [learned[x] for x in COMMANDS],
        learned["threshold"],
        [learned[x] for x in WEIGHTS],
    )
    return learned | check


def panel():
    cfg = json.loads((ROOT / f"configs/{NAME}.json").read_text())
    solutions = []
    candidates = []
    for task, box in product(cfg["tasks"], BOXES):
        noisy = task == "probe_noisy"
        for s in cfg["seeds"] if noisy else [-1]:
            obs = observations(task, s if noisy else 0)
            params = fit(*obs, box)
            key = dict(task=task, box=box, seed=s)
            for i, pair in enumerate(params):
                for j, (mse, a, b, n) in enumerate(pair):
                    candidates.append(
                        dict(
                            **key,
                            channel=i,
                            order=j + 1,
                            mse=mse,
                            a=a,
                            b=b,
                            iterations=int(n),
                        )
                    )
            d = rule(params)
            sol = dict(**key, direct=int((chosen(params)[:, 2] == 0).sum()), **d)
            solutions.append(sol)
            print(
                task,
                box,
                s,
                sol["direct"],
                d["result"],
                round(d["lower"], 6),
                round(d["upper"], 6),
                flush=True,
            )
    write_csv(OUT / "probe_rates.csv", candidates)
    write_csv(OUT / "probe_physical.csv", solutions)


if __name__ == "__main__":
    panel()
