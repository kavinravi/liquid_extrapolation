"""Finite lower and upper bounds for average input sensitivity and noisy resets."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy

from harness.storage import require
from scripts import mixing_tail as tail
from study.run import configure, file_hash

NAME = "mixing_sensitivity"
BUDGET = 2.0 ** np.arange(-2, 16)
ROOT = tail.base.ROOT
REF = ROOT / "results/sweeps" / tail.NAME


def rings(radius):
    """Bins of integer squared radius, then larger bins used only for the exit power."""
    end = 2 * radius**2
    edges = [1]
    while edges[-1] <= end:
        x = edges[-1]
        edges.append(min(end + 1, x + max(1, x // 1024)))
    lo = np.array(edges[:-1])
    hi = np.array(edges[1:]) - 1
    grid = np.arange(radius + 1) ** 2
    bins = np.empty((radius, radius + 1), dtype=np.intp)
    for start in range(0, radius, 128):
        rows = grid[1 + start : 1 + start + 128]
        bins[start : start + 128] = np.searchsorted(hi, rows[:, None] + grid)
    return lo, hi, bins


def optimistic(lo, hi, survivors, peak):
    """Most favorable placement of the untracked probability given a ceiling per mode."""
    missing = max(0.0, 1 - survivors.sum())
    more = hi[-1] * 1.02 ** np.arange(1, 1801)
    ends = np.r_[hi, more]
    count = np.pi * (np.sqrt(ends) + np.sqrt(0.5)) ** 2 - 1
    cumulative = np.minimum(missing, peak * count)
    bounds = np.r_[lo, hi[-1], more]
    extra = np.diff(np.r_[0.0, cumulative, missing])
    extra[: len(lo)] += survivors
    require(len(bounds) == len(extra) and extra.min() >= 0, "Invalid lost power")
    return bounds, extra


def risks(frequency2, mass, budget):
    """Maximize the concave derivative-budget dual and price Gaussian reset noise."""
    keep = mass > 0
    t, p = frequency2[keep].astype(float), mass[keep]
    cost = budget**2
    lo = np.zeros_like(cost)
    hi = 1 / cost
    for _ in range(57):
        mid = (lo + hi) / 2
        high = ((1 + mid[:, None] * t) ** -2) @ (p * t) > cost
        lo[high] = mid[high]
        hi[~high] = mid[~high]
    values = 1 - (1 / (1 + hi[:, None] * t)) @ p - hi * cost
    noise = 1 - np.exp(-t / cost[:, None]) @ p
    return values, values + cost * (hi - lo), noise


def price(lo, hi, p, peak, eps, budgets=BUDGET):
    t, mass = optimistic(lo, hi, p, peak)
    low, _, lower = risks(t, mass, budgets)
    _, high, upper = risks(hi, p, budgets)
    for d, lb, h, g, u in zip(budgets, low, high, lower, upper, strict=True):
        require(lb <= h + 1e-10 and g <= u + 1e-10, "Reversed bounds")
        yield dict(
            budget=d,
            floor=max(0.0, lb - eps),
            ceiling=min(1.0, max(0.0, h + eps, lb - eps)),
            noise_floor=max(0.0, g - eps),
            noise_ceiling=min(1.0, max(0.0, u + eps, g - eps)),
        )


def compute(archive, radius, steps, reference=None):
    tic = perf_counter()
    lo, hi, bins = rings(radius)
    blocks = list(tail.tiles(radius, 128))
    p = tail.w.start(radius)
    peak = 0.0
    eps = 2 * (np.e / 4) ** 140 / (1 - (np.e / 4) ** 2)
    archive.save("rings", lo=lo, hi=hi, budget=BUDGET)
    for step in range(steps + 1):
        if step:
            spikes, gap, clipped = tail.step(p, blocks)
            peak += spikes.max()
        else:
            spikes = np.zeros(len(p))
            gap = clipped = 0.0
        power = 4 * np.bincount(bins.ravel(), weights=p[1:].ravel(), minlength=len(lo))
        survival = tail.w.mass(p)
        require(abs(power.sum() - survival) < 1e-10, "Different radial power")
        if reference:
            row = reference[step]
            require(
                float(row["survival"]) == survival and float(row["exit_peak"]) == spikes.max(),
                "Changed propagation",
            )
        archive.save(f"power_{step}", power=power, peaks=spikes)
        for r in price(lo, hi, power, peak, step * eps):
            yield dict(
                t=step,
                **r,
                survival=survival,
                exit_peak=peak,
                alias=step * eps,
                gap=gap,
                clipped=clipped,
                elapsed_s=perf_counter() - tic,
            )
        if step % 4 == 0:
            print(step, round(perf_counter() - tic, 3), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    configure()
    archive = tail.base.Archive(NAME, args.replay)
    path = REF / "bounds.csv"
    require(
        file_hash(path) == json.loads((REF / "manifest.json").read_text())["files"][path.name],
        "Changed reference",
    )
    with path.open() as f:
        reference = {int(r["t"]): r for r in csv.DictReader(f)}
    rows = list(compute(archive, tail.RADIUS, tail.base.STEPS, reference))
    sources = [
        Path(__file__),
        Path(tail.__file__),
        Path(tail.w.__file__),
        Path(tail.base.__file__),
        ROOT / f"notes/{NAME}.md",
        path,
        REF / "manifest.json",
    ]
    env = (
        json.loads((archive.out / "manifest.json").read_text())["environment"]
        if args.replay
        else tail.base.environment("cpu") | dict(scipy=scipy.__version__, precision="float64")
    )
    archive.finish(dict(bounds=rows), sources, radius=tail.RADIUS, environment=env)
    print(len(rows), flush=True)
