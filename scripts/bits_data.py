"""Public programs and anonymous recorded comparison pairs. No levels in the export."""

import json
import os

import numpy as np

from contexts import COUNT
from differentials import ENDS, partners, rapid
from harness.storage import require
from scripts.bits_transfer import GRIDS, intervals
from scripts.tank_maps import commands, pump
from scripts.tank_transfer import INPUT, data
from voltages import windows
from voltages.record import records


def endpoints(u, grid):
    first = 4 if grid == "novel" else 0
    return np.concatenate(
        [windows(line, grid == "novel") for line in u[first : first + 4]]
    )


def schedule():
    x = {"water": commands(pump(INPUT / "U.csv")[1], "hold")}
    u, _ = records()
    for g in ("ordinary", "novel"):
        times = endpoints(u, g)
        cut = times[:, 0, None]
        query = times[:, 1:]
        history = cut + np.arange(1 - COUNT, 1)
        z = x[g] = np.zeros((len(times), COUNT + 4, 3))
        code = np.arange(4).repeat(4) + (4 if g == "novel" else 0)
        z[..., 0] = u[code[:, None], np.column_stack((history, query))]
        z[:, :COUNT, 2] = 1 / 8
        z[:, COUNT:, 2] = np.diff(times, axis=1) / 8
    z = x["rapid"] = np.zeros((1, len(ENDS), 3))
    z[0, :, 0] = np.r_[0, -np.ones(5), np.zeros(6), 1, 1, 0, 0]
    z[0, :, 2] = np.diff(ENDS, prepend=-10) / 80
    return x


def export():
    return (
        json.dumps(
            {g: v.tolist() for g, v in schedule().items()},
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    ).encode()


def signs(x):
    return np.where(np.abs(x) <= 1e-9, 0, np.sign(x)).astype(np.int8)


def measured(grid):
    """Return one orientation. The other negates both bits and target signs."""
    require(grid in GRIDS, "Unknown grid")
    if grid == "water":
        _, h, y = data()
        z = np.concatenate((h, y), -1)
        d = (z[:, :, 0] - z[:, :, 1]).reshape(-1, z.shape[-1])
        origin = np.arange(len(h)).repeat(h.shape[1])
        unit = np.tile(np.arange(h.shape[1]), len(h))
    elif grid == "rapid":
        unit, code, v, u = rapid(os.environ["RAPID_FILE"])
        require(
            np.array_equal(u, schedule()[grid][0, :, 0]), "Different Rapid waveform"
        )
        d = 1000 * (v - v[partners(unit, code, grid)])
        origin = np.zeros(len(v), int)
    else:
        u, tables = records()
        owner, code, v = tables[grid]
        delta = v - v[partners(owner, code, grid)]
        origin = (
            (code - (4 if grid == "novel" else 0))[:, None] * 4 + np.arange(4)
        ).ravel()
        times = endpoints(u, grid)[origin]
        idx = np.column_stack(
            (times[:, 0, None] + np.arange(1 - COUNT, 1), times[:, 1:])
        )
        d = 1000 * delta[np.arange(len(v)).repeat(4)[:, None], idx]
        unit = owner.repeat(4)
    require(
        np.isfinite(d).all() and len(d) == len(unit) == len(origin),
        "Misaligned records",
    )
    observed = signs(intervals(d[:, :COUNT]))
    diffs = intervals(d[:, COUNT - 1 :])
    return origin, unit, observed, np.where(np.abs(diffs) <= 1e-9, 0.0, diffs)
