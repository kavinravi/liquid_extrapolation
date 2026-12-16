"""Compare adaptive calibration probes at fixed scalar budgets on fresh hidden systems."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

import curves as c
from harness.storage import require
from scripts import curves_design as design, curves_identification as parent
from scripts.endpoint_study import Archive
from scripts.sweep_summary import OUT
from src.pilot import ROOT, environment
from study.run import configure

NAME = "curves_active"
FULL = NAME + "_replication"
PILOT = 62991
SEEDS = tuple(range(62101, 62133))
NODES = {8192: (16, 32), 32768: (16, 32, 64, 128), 131072: (32, 64, 128, 256)}
LENGTHS = (4, 8, 16, 24, 32, 48)
CASES = 1024


def designs():
    for budget, sizes in NODES.items():
        for n in sizes:
            for cap, method in [
                (0, "base"),
                (4, "single"),
                (2, "repeat"),
                (2, "stretch"),
                (4, "repeat"),
                (4, "stretch"),
            ]:
                yield budget, n, cap, method
            if budget - 320 >= 8 * 32 * n * 4 / 3:
                yield budget, n, 8, "repeat"
                yield budget, n, 8, "stretch"


def fit(sys, seed, budget, n, cap, policy, noise):
    used = tokens = 0
    log = {}

    def ask(x, counts):
        nonlocal used, tokens
        next_count = used + int(counts.sum())
        require(
            x.shape[1] <= max(cap, 1)
            and x.shape[2] == 15
            and len(x) == len(counts)
            and np.all(counts >= 1)
            and next_count <= budget
            and np.all(np.linalg.norm(x[:, :, 6:11], axis=-1) <= 3 + 1e-12)
            and np.all(x[:, :, 14] == 1)
            and np.isfinite(x).all(),
            "Invalid experiment",
        )
        clean = c.observe(x, sys)
        returns = np.repeat(clean, counts) + noise[used:next_count]
        label = f"at_{used}_"
        log.update(
            {
                label + name: a
                for name, a in dict(
                    reset=x[:, 0, :2],
                    query=x[:, -1, 11:14],
                    symbol=x[:, :, 2:6].argmax(2).astype(np.uint8),
                    pulse=x[:, :, 6:11],
                    counts=counts,
                    clean=clean,
                    readings=returns,
                ).items()
            }
        )
        used = next_count
        tokens += int(counts.sum()) * x.shape[1]
        return np.add.reduceat(returns, counts.cumsum() - counts) / counts

    axes, states = design.estimate(ask, seed, n, budget, cap, policy)
    require(
        used == budget
        and np.isfinite(states).all()
        and np.max(abs(np.linalg.norm(states, axis=3) - 1)) < 1e-10,
        "Incomplete calibration",
    )
    return axes, states, tokens, log


def field(sys, axes, states):
    k, idx = np.indices((4, 2048)).reshape(2, -1)
    angles = idx * (2 * np.pi / 2048)
    true = sys.field(k, angles)
    grids = states.shape[2]
    nodes = true.reshape(4, 2048, 5)[:, :: 2048 // grids]
    deltas = np.linalg.norm(states - nodes, axis=-1)
    errs = []
    for deriv in (False, True):
        pred = design.interpolate(states[-1], k, angles, deriv)
        target = sys.field(k, angles, True) if deriv else true
        term = np.where(
            (axes[k] == sys.axes[k])[:, None], (pred - target) ** 2, pred**2 + target**2
        )
        errs.append(np.sqrt(term.sum(1).mean()))
    return deltas, dict(
        wrong=int((axes != sys.axes).sum()),
        grid=np.sqrt((deltas[-1] ** 2).mean()),
        worst=deltas[-1].max(),
        field=errs[0],
        tangent=errs[1],
    )


def assess(x, truth, axes, v):
    tic = perf_counter()
    standard = dict(design.forecast(x, axes, v, LENGTHS))
    elapsed = perf_counter() - tic
    rows = []
    arrays = {}
    for t, wide in design.forecast(x, axes, v, LENGTHS, np.longdouble):
        pred = wide.astype(float)
        require(np.isfinite(pred).all() and np.isfinite(standard[t]).all(), "Invalid forecast")
        arrays[f"pred_{t}"] = pred
        arrays[f"double_{t}"] = standard[t]
        results = parent.scores(pred, truth[t])
        rows.append(dict(t=t, max_gap=abs(pred - standard[t]).max(), **results))
    return rows, arrays, elapsed


def run(seed, worker, name, replay):
    archive = Archive(f"{name}/{seed}", replay)
    x = c.generate(seed, False, CASES, max(LENGTHS), 3.0)
    noise = c.mixing.noise(seed, max(NODES))
    archive.save("inputs", words=x, noise=noise)
    rows, estimates = [], []
    for law in c.LAWS:
        sys = c.system(seed, law)
        truth = {}
        shared = {k: a for k, a in vars(sys).items() if isinstance(a, np.ndarray)}
        gap = 0.0
        for t in LENGTHS:
            data = c.prefix(x, t)
            standard = c.observe(data, sys)
            truth[t] = c.observe(data, sys, np.longdouble).astype(float)
            gap = max(gap, abs(standard - truth[t]).max())
            shared[f"truth_{t}"] = truth[t]
            shared[f"double_{t}"] = standard
        archive.save(law, **shared)
        checks = {}
        for budget, n, cap, policy in designs():
            tic = perf_counter()
            axes, states, tokens, raw = fit(sys, seed, budget, n, cap, policy, noise)
            elapsed = perf_counter() - tic
            if policy in ("stretch", "repeat"):
                key = budget, n, cap
                require(tokens == checks.setdefault(key, tokens), "Token mismatch")
            errs, stats = field(sys, axes, states)
            tag = dict(law=law, seed=seed, budget=budget, nodes=n, cap=cap, policy=policy)
            tests, pred, measurement = assess(x, truth, axes, states[-1])
            rows.extend(tag | r for r in tests)
            estimates.append(
                tag | stats | dict(tokens=tokens, fit_s=elapsed, test_s=measurement, truth_gap=gap)
            )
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
        OUT / name / f"environment_{worker}.json",
        ROOT / f"notes/{NAME}.md",
        *[Path(obj.__file__) for obj in (c, c.mixing, design, parent, parent.fit)],
    ]
    if name == FULL:
        sources.append(ROOT / f"notes/{FULL}.md")
    archive.finish(dict(scores=rows, estimates=estimates), sources, seed=seed, cases=CASES)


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
        run(seed, worker, name, args.replay)
