"""Bracket the best sign choice any fixed two-reading linear score can make."""

import json
import math

import numpy as np
from scipy.special import ndtr

from harness.storage import require
from scripts import crossover_contrasts as test
from scripts.compare import write_csv
from scripts.crossover import LAWS, NOISE, draws, panel
from scripts.sweep_summary import OUT
from src.pilot import ROOT


def grid(aligned, count=2048):
    """Rows are signed two-dimensional means divided by noise standard deviation."""
    require(
        aligned.ndim == 2
        and aligned.shape[1] == 2
        and len(aligned)
        and np.isfinite(aligned).all()
        and count >= 4
        and count % 2 == 0,
        "Invalid angular grid",
    )
    theta = np.arange(count // 2) * (2 * math.pi / count)
    score = ndtr(-aligned @ np.stack((np.cos(theta), np.sin(theta)))).mean(0)
    curvature = np.mean(1.0 + (aligned**2).sum(1)) / math.sqrt(2 * math.pi * math.e)
    return np.r_[score, 1 - score], curvature


def bracket(curve, curvature):
    step = 2 * math.pi / len(curve)
    i = int(np.argmin(curve))
    best = curve[i]
    return dict(
        angle_deg=i * 360 / len(curve),
        lower=max(0.0, best - curvature * step**2 / 8),
        upper=best,
    )


def bounds(seed):
    params = draws(seed)
    samples = {name: panel(name, params) for name in LAWS}
    for index, deadline in enumerate(("short", "long")):
        tables = {}
        for name, pairs in samples.items():
            z = np.concatenate(
                [
                    np.sign(target[:, index, None]) * pulse[:, :2]
                    for target, pulse, _ in pairs
                ]
            )
            tables[name] = grid(z / NOISE)
        for name, laws in test.PANELS.items():
            curves, limits = zip(*(tables[law] for law in laws), strict=True)
            b = bracket(np.mean(curves, axis=0), np.mean(limits))
            if name == "transport" and deadline == "long":
                np.testing.assert_allclose(curves[0], 0.5, atol=1e-12, rtol=0)
                b = dict(angle_deg=0.0, lower=0.5, upper=0.5)
            yield dict(seed=seed, panel=name, deadline=deadline, **b)


def main():
    methods = test.frozen.methods(
        json.loads((ROOT / "configs/commission_dev_low.json").read_text())["models"]
    )
    records = test.collect(methods)
    rows = [row for s in test.SEEDS for row in bounds(s)]
    require(len(rows) == 320, "Missing linear limits")
    keys = {(r["panel"], r["deadline"], r["seed"]): r["lower"] for r in rows}
    summaries = []
    for name, laws in test.PANELS.items():
        for m in (*methods, *test.FIXED):
            values = test.group(records, m, laws)
            for query in ("short", "long", "split", "far"):
                t = "short" if query == "short" else "long"
                floor = np.array([keys[name, t, s] for s in test.SEEDS])
                difference = values["two_" + query] - floor
                require(
                    difference.min() >= -1e-12, "Linear rule beat directional limit"
                )
                summaries.append(
                    dict(
                        panel=name,
                        model=m,
                        query=query,
                        lower=floor.mean(),
                        error=values["two_" + query].mean(),
                        min_excess=difference.min(),
                        mean_excess=difference.mean(),
                    )
                )
    write_csv(OUT / "crossover_limit.csv", rows)
    write_csv(OUT / "crossover_excess.csv", summaries)
    print(len(rows), "brackets", len(summaries), "methods by panel and query")


if __name__ == "__main__":
    main()
