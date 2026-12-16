"""Can a frozen encoder choose a single sampling time under bounded delay drift?"""

import argparse
from pathlib import Path

import numpy as np

from contexts import COUNT, NOISE
from harness.storage import require
from scripts import frozen, sensing_transfer as sensing

A = 0.8
R = A / np.hypot(A, NOISE)
BOUND = 0.25
SOURCES = ("sector_transfer", *sensing.SOURCES)
GRIDS = ("raw", "shifted")
CONTROLS = (*sensing.FIXED, "second", "midpoint")
ENDS = np.array([5, 8, 11])


def unit(angle):
    return np.stack((np.cos(angle), np.sin(angle)), axis=-1)


LINES = unit(np.arange(3) * np.pi / 3)


def arc(b):
    require(0 <= b <= 1, "Invalid mass")
    return np.arctan2(b, 1 - b)


def limit(k, b=BOUND):
    require(k in (1, 2, 3), "Need one to three times")
    angle = np.pi / (2 * k) + arc(b) / 2
    return R * np.cos(angle) if angle < np.pi / 2 else 0.0


def worst(direction, center, b=BOUND):
    """Worst signed correlation on a circular arc, including an interior antipode."""
    dot = (direction * center).sum(-1)
    angle = np.arccos(np.clip(dot, -1, 1))
    cosine = np.cos(np.minimum(np.pi, angle + arc(b) / 2))
    return np.where(np.any(direction, axis=-1), R * cosine, 0.0)


def calibration():
    u = np.zeros((1, COUNT, 2))
    u[0, :9] = A * LINES.repeat(3, axis=0)
    return u, np.full(u.shape[:-1], 0.25)


def programs(seed, n=360):
    offset = np.random.default_rng([961127, seed]).random()
    alpha = (2 * np.pi / n) * (np.arange(n) + offset).repeat(2)
    s = np.tile([-1, 1], n)
    v = A * unit(alpha)
    w = s[:, None] * sensing.turn(v)
    x = np.stack((v, w, np.zeros_like(w)), 1)
    u = np.stack((x, -x, sensing.turn(x), -sensing.turn(x)), 1)
    mid = unit(alpha + s * (np.pi / 2 - arc(BOUND) / 2))
    return u, np.stack((mid, sensing.turn(mid)), axis=1)


def policy(net, programs, centers, grid):
    require(grid in GRIDS, "Unexpected alignment")
    if isinstance(net, str) and net in ("midpoint", "second"):
        directions = centers if net == "midpoint" else programs[:, ::2, 1] / A
        dot = directions @ LINES.T
        return dot**2, dot
    raw, dt = calibration()
    x = sensing.encode(net, raw, dt) - sensing.encode(net, np.zeros_like(raw), dt)
    if grid == "shifted":
        # Remove .75 of known dead time from both queries and calibration.
        programs = programs[:, :, :2]
        lengths = (0.625, 0.5)
        idx = ENDS - 3
    else:
        lengths = (0.625, 0.625, 0.625)
        idx = ENDS
    t = np.broadcast_to(lengths, programs.shape[:-1])
    z = sensing.encode(net, programs, t)[..., -1, :]
    _, gains, coefficients, _ = sensing.design(x, z[:, ::2] - z[:, 1::2])
    return gains[..., idx], coefficients[..., idx]


def risk(gains, coefficients, centers):
    require(np.isfinite(gains).all() and np.isfinite(coefficients).all(), "Bad map")
    idx = gains.argmax(-1)
    signed = np.sign(coefficients)[..., None] * LINES
    correlations = worst(signed, centers[..., None, :])
    r = np.take_along_axis(correlations, idx[..., None], -1)[..., 0]
    switched = np.take_along_axis(correlations, idx[:, ::-1, None], -1)[..., 0]
    certified = r > 2**-0.5
    mistakes = sensing.error(r)
    scores = dict(
        uncovered=1 - certified.all(-1).mean(),
        single=1 - certified.mean(),
        error=mistakes.mean(),
        loss=sensing.loss(r).mean(),
        maximum=mistakes.max(),
        switched=sensing.error(switched).mean(),
        changed=(idx[:, 0] != idx[:, 1]).mean(),
    )
    return scores, dict(
        gain=gains,
        coefficient=coefficients,
        index=idx,
        worst=correlations,
        passed=certified,
    )


def evaluate(seeds, net):
    rows, arrays = [], {}
    for seed in seeds:
        u, mid = programs(seed)
        if net is None:
            arrays[f"{seed}_programs"] = u
            arrays[f"{seed}_centers"] = mid
        for m in CONTROLS if net is None else ("net",):
            for grid in GRIDS:
                g, c = policy(m if net is None else net, u, mid, grid)
                values, trace = risk(g, c, mid)
                rows.append(dict(case_seed=seed, control=m, grid=grid, **values))
                for k, v in trace.items():
                    arrays[f"{seed}_{m}_{grid}_{k}"] = v
    return rows, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    seeds = frozen.BLOCKS[args.study.name]
    frozen.run(
        args.study,
        args.output,
        args.record,
        [Path(__file__).with_name(k + ".py") for k in SOURCES],
        lambda seed, net: evaluate([seed] if seed else seeds, net),
    )


if __name__ == "__main__":
    main()
