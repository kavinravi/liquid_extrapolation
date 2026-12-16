"""Measure an arbitrary site, then move to a shared location for every further pulse."""

import argparse
from itertools import product
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from harness.storage import require
from scripts import curves_active as a, curves_design as d, curves_window as w
from scripts.endpoint_study import Archive
from src.pilot import ROOT, environment
from study.run import configure

original, balanced = d.probes, d.counts
active_fit = a.fit


def representatives(axes):
    return np.array([np.flatnonzero(axes == i)[0] for i in (0, 1)])


def route(axes, value, steps):
    x, gain = w.probes(original, axes, value, steps, "stretch", "pool", "pool")
    if steps < 3:
        return x, gain
    n = value.shape[1]
    require(n % 4 == 0, "A quarter turn must land on the grid")
    index = np.arange(n)
    delta = (index + n // 4) % (n // 2) - n // 4
    target = (index - delta) % n
    distance = delta * (2 * np.pi / n)
    main = representatives(axes)
    other = main[1 - axes]
    slope = w.directions("pool", value, steps)
    view = x.reshape(4, n, 8, steps, 15)
    # The component along the estimated velocity changes the nominal position.
    # The remaining length amplifies deviations from this position.
    speed = np.sqrt(9 - distance**2)
    turn = (
        speed[None, :, None] * slope[other, 0, None]
        - distance[None, :, None] * value[other, 0, None]
    )
    view[:, :, :, 1, 6:11] = turn[:, :, None, :]
    view[:, :, :, 2::2, 2:6] = np.eye(4)[main[axes], None, None, None, :]
    view[:, :, :, 2::2, 6:11] = 3 * slope[main[axes, None], target][:, :, None, None, :]
    if steps % 2 == 0:
        view[:, :, :, -1, 13] = (-np.pi / 2 - target * (2 * np.pi / n))[None, :, None]
    prev, gain = 1, speed
    for _ in range(2, steps):
        prev, gain = gain, 3 * gain + prev
    return x, gain[None, :, None]


def focus(axes, n, size, total, rng):
    width = size // (4 * n)
    require(width in (4, 5) and size == 4 * n * width and total >= size, "Bad block dimensions")
    extra = (total - size) // (8 * 4 * width)
    r = balanced(size, total - 4 * width * extra, rng).reshape(4, n, width)
    r[representatives(axes), :: n // 2] += extra
    return r.ravel()


def pool(value, step):
    span = value.shape[1] // (64 * 2**step)
    if span == 0:
        return value
    return d.unit(sum(np.roll(value, j, axis=1) for j in range(-span, span + 1)))


def expand(value, n):
    if value.shape[1] == n:
        return value
    require(n > value.shape[1] and n % value.shape[1] == 0, "Grids must be nested")
    k, j = np.indices((4, n)).reshape(2, -1)
    out = d.interpolate(value, k, j * (2 * np.pi / n)).reshape(4, n, 5)
    skip = n // value.shape[1]
    out[:, ::skip] = value
    return out


def estimate(ask, seed, n, budget, cap, policy):
    path, allocation, smooth = policy.split("_")
    require(
        path in ("local", "route")
        and allocation in ("equal", "focus")
        and smooth in ("raw", "pool", "grow")
        and n % 16 == 0
        and cap >= 4,
        "Invalid design",
    )
    rng = np.random.default_rng([62501, seed, n, budget])
    axes = d.wiring(ask)
    share = 2 * (3 * (budget - 320) // (8 * cap))

    def counts(size, total, rng):
        if allocation == "focus":
            return focus(axes, count, size, total, rng)
        return balanced(size, total, rng)

    def probes(axes, value, steps, mode):
        if path == "route":
            return route(axes, value, steps)
        return w.probes(original, axes, value, steps, mode, "pool", "pool")

    with patch.multiple(d, counts=counts, probes=probes):
        count = n // 4 if smooth == "grow" else n
        value = d.initial(ask, axes, count, budget - 320 - share * cap, rng)
        states = [expand(value, n)]
        for step in range(cap):
            if smooth == "grow" and step in (1, 3):
                count *= 2
            center = pool(value, step) if smooth == "pool" else expand(value, count)
            value = d.refine(ask, axes, center, step + 1, "stretch", share, rng)
            states.append(expand(value, n))
    return axes, np.stack(states)


def fit(*args):
    with patch.object(d, "estimate", estimate):
        return active_fit(*args)


NAME = "curves_anchor"
FULL = NAME + "_replication"
PILOT = 62993
SEEDS = tuple(range(62301, 62333))
FACTORS = (("local", "route"), ("equal", "focus"), ("raw", "pool", "grow"))


def designs():
    for size in w.SIZES:
        for keys in product(*FACTORS):
            yield *size, "_".join(keys)


class StageArchive(Archive):
    def __init__(self, name, replay):
        super().__init__(name, replay)
        self.stages = []

    def finish(self, tables, sources, **tags):
        sources.extend(
            [
                Path(__file__),
                Path(w.__file__),
                ROOT / f"notes/{NAME}.md",
                ROOT / "notes/curves_window.md",
            ]
        )
        if self.out.parent.name == FULL:
            sources.append(ROOT / f"notes/{FULL}.md")
        super().finish(tables | dict(stages=self.stages), sources, **tags)

    def save(self, stem, **arrays):
        if "errors" in arrays:
            # Score interpolated locations too, even before the final grid expansion.
            for step, e in enumerate(arrays["errors"]):
                self.stages.append(dict(seed=int(self.out.name), model=stem, step=step,
                                        sites=e.size, misses=int((e > .001).sum()),
                                        rms=np.sqrt(np.mean(e**2)), median=np.median(e), worst=e.max()))
        super().save(stem, **arrays)


def run(worker, replay):
    configure()
    name = NAME if worker is None else FULL
    seeds = (PILOT,) if name == NAME else SEEDS[worker::4]
    path = a.OUT / name / f"environment_{worker or 0}.json"
    if not replay:
        path.parent.mkdir(exist_ok=True)
        with path.open("x") as f:
            json.dump(
                environment("cpu") | dict(seeds=seeds, precision=np.finfo(np.longdouble).nmant),
                f,
                indent=2,
            )
    env = json.loads(path.read_text())
    require(
        env["seeds"] == list(seeds) and env["precision"] == np.finfo(np.longdouble).nmant >= 63,
        "Changed setup",
    )
    with patch.multiple(a, designs=designs, fit=fit, Archive=StageArchive):
        for seed in seeds:
            a.run(seed, worker or 0, name, replay)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=int, choices=range(4))
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    run(args.worker, args.replay)
