"""Change only the directions used for amplification, preserving the original estimation routine."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from harness.storage import require
from scripts import curves_active as a, curves_design as d
from scripts.endpoint_study import Archive
from scripts.sweep_summary import OUT
from src.pilot import ROOT, environment
from study.run import configure


def slope(value, span):
    """Fit a line to the symmetric angular window around each point."""
    n = value.shape[1]
    require(1 <= span < n // 2, "Invalid slope window")
    if span == 1:
        return d.tangent(value)
    diff = sum(
        j * (np.roll(value, -j, axis=1) - np.roll(value, j, axis=1)) for j in range(1, span + 1)
    )
    return perpendicular(value, diff)


def perpendicular(value, raw):
    diff = raw - (raw * value).sum(-1, keepdims=True) * value
    return np.where(
        np.linalg.norm(diff, axis=2, keepdims=True) > 1e-12,
        d.unit(diff),
        d.complement(value)[..., 0, :],
    )


def directions(method, value, step, oracle=None):
    if method == "ideal":
        require(oracle is not None, "No reference available")
        return perpendicular(value, oracle)
    if method == "near":
        return d.tangent(value)
    require(method in ("pool", "fixed"), "Unknown slope")
    divisor = 32 * 2 ** (step - 2 if method == "pool" else 0)
    return slope(value, max(1, value.shape[1] // divisor))


def probes(original, axes, value, steps, mode, site, partner, oracle=None):
    """Leave the first pulse and the terminal query untouched, even in the oracle diagnosis."""
    require(
        mode == "stretch" and (oracle is None or "ideal" in (site, partner)), "Unexpected design"
    )
    x, gain = original(axes, value, steps, mode)
    if steps == 1:
        return x, gain
    n = value.shape[1]
    view = x.reshape(4, n, 8, steps, 15)
    opposite = np.array([np.flatnonzero(axes != i)[0] for i in axes])

    def assign(t, method):
        vectors = directions(method, value, steps, oracle)
        target = view[:, :, :, t, 6:11]
        if t == 1:
            target[:] = 3 * vectors[opposite, 0, None, None, :]
        else:
            target[:] = 3 * vectors[:, :, None, :]
        view[:, :, :, t::2, 6:11] = target[:, :, :, None, :]

    assign(1, partner)
    if steps > 2:
        assign(2, site)
    return x, gain


def fit(sys, seed, budget, n, cap, site, partner, noise):
    oracle = None
    if "ideal" in (site, partner):
        k, i = np.indices((4, n))
        oracle = sys.field(k, i * (2 * np.pi / n), True)
    original = d.probes

    def queries(axes, value, steps, mode):
        return probes(original, axes, value, steps, mode, site, partner, oracle)

    with patch.object(d, "probes", queries):
        return a.fit(sys, seed, budget, n, cap, "stretch", noise)


SIZES = ((32768, 64, 4), (32768, 128, 4), (32768, 64, 8), (131072, 128, 8), (131072, 256, 8))
MODES = ("near", "pool", "ideal")
NAME = "curves_window"
FULL = NAME + "_replication"
PILOT = 62992
SEEDS = tuple(range(62201, 62233))


def designs():
    for budget, n, cap in SIZES:
        for left in MODES:
            for right in MODES:
                yield budget, n, cap, left + "_" + right
        yield budget, n, cap, "fixed_fixed"


def diagnostic(states, sys, site, partner):
    n = states.shape[2]
    k, i = np.indices((4, n))
    angles = i * (2 * np.pi / n)
    truth = sys.field(k, angles, True)
    center = sys.field(k, angles)
    for step in range(2, len(states)):
        value = states[step - 1]
        row = dict(step=step)
        for key, method in (("site", site), ("partner", partner)):
            w = directions(method, value, step, truth if method == "ideal" else None)
            align = (w * truth).sum(2)
            bias = (w * center).sum(2)
            if key == "partner":
                opposite = np.array([np.flatnonzero(sys.axes != j)[0] for j in sys.axes])
                align, bias = align[opposite, 0], bias[opposite, 0]
            row.update(
                {
                    key + "_mean": align.mean(),
                    key + "_min": align.min(),
                    key + "_negative": (align <= 0).mean(),
                    key + "_rms": np.sqrt((bias**2).mean()),
                }
            )
        yield row


def run(seed, path, replay):
    name = path.parent.name
    archive = Archive(f"{name}/{seed}", replay)
    x = a.c.generate(seed, False, a.CASES, max(a.LENGTHS), 3.0)
    noise = a.c.mixing.noise(seed, max(a.NODES))
    archive.save("inputs", words=x, noise=noise)
    rows, estimates, angles = [], [], []
    for law in a.c.LAWS:
        sys = a.c.system(seed, law)
        truth = {}
        shared = {k: v for k, v in vars(sys).items() if isinstance(v, np.ndarray)}
        gap = 0.0
        for t in a.LENGTHS:
            data = a.c.prefix(x, t)
            standard = a.c.observe(data, sys)
            truth[t] = a.c.observe(data, sys, np.longdouble).astype(float)
            gap = max(gap, abs(standard - truth[t]).max())
            shared[f"truth_{t}"] = truth[t]
            shared[f"double_{t}"] = standard
        archive.save(law, **shared)
        for budget, n, cap, policy in designs():
            site, partner = policy.split("_")
            tic = perf_counter()
            axes, states, tokens, raw = fit(sys, seed, budget, n, cap, site, partner, noise)
            elapsed = perf_counter() - tic
            if policy == "near_near":
                initial = states[:2]
            np.testing.assert_array_equal(states[:2], initial)
            errs, stats = a.field(sys, axes, states)
            tag = dict(law=law, seed=seed, budget=budget, nodes=n, cap=cap, policy=policy)
            tests, pred, measurement = a.assess(x, truth, axes, states[-1])
            rows.extend(tag | r for r in tests)
            estimates.append(
                tag | stats | dict(tokens=tokens, fit_s=elapsed, test_s=measurement, truth_gap=gap)
            )
            angles.extend(tag | r for r in diagnostic(states, sys, site, partner))
            archive.save(
                f"{law}_{budget}_{n}_{policy}_{cap}",
                axes=axes,
                states=states,
                errors=errs,
                **raw,
                **pred,
            )
        print(seed, law, len(estimates), len(rows), flush=True)
    sources = [
        Path(__file__),
        path,
        ROOT / f"notes/{NAME}.md",
        *[Path(obj.__file__) for obj in (a, a.c, a.c.mixing, d, a.parent, a.parent.fit)],
    ]
    if name == FULL:
        sources.append(ROOT / f"notes/{FULL}.md")
    archive.finish(
        dict(scores=rows, estimates=estimates, angles=angles), sources, seed=seed, cases=a.CASES
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=int, choices=range(4))
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    configure()
    worker = args.worker or 0
    name = NAME if args.worker is None else FULL
    seeds = (PILOT,) if name == NAME else SEEDS[worker::4]
    path = OUT / name / f"environment_{worker}.json"
    if not args.replay:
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
    for seed in seeds:
        run(seed, path, args.replay)
