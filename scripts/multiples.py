"""Longer held intervals. Use the same one-step cells at several numbers of evaluations."""

import csv
import json
import math
import time
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from statistics import fmean
from unittest.mock import patch

import numpy as np
import torch

import offgrid
from extension import paths, structured
from extension.flow import STEP
from fractional import installed
from harness import build_model
from offgrid.tableau import cardinal, tableau
from scripts.alias_scores import rms
from scripts.compare import effect, holm, write_csv
from scripts.offgrid_scores import MODELS, PARENT
from scripts.resumed_study import load_resumed
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import configure, file_hash, write_json

DEST = OUT / "multiples"
RULES = ("unit", "blend", "repeat2", "repeat4", "staged", "newton")
TIMES = (1.0, 1.5, 2.5, 3.5, 4.5)


@lru_cache(maxsize=32)
def scheme(t, rule):
    """Normalize the integer prefix and the remaining triangular formula."""
    if rule not in RULES or not 1 <= t < 5:
        raise ValueError("Unknown rule or unsupported time")
    k = int(t)
    if rule == "unit" or k == t:
        return (1 if rule == "unit" else k), (), ()
    if rule == "blend":
        return k, ((),), (t - k,)
    m = {"repeat2": 1, "repeat4": 2}.get(rule, k + 1)
    prefix = k + 1 - m
    x = Fraction(t) - prefix
    n = 2 * m
    if rule == "newton":
        lagrange = [cardinal(x, n + 1, i) for i in range(n + 1)]
        b = [sum(lagrange[j + 1 :]) for j in range(n)]
        a = [[1] * i for i in range(n)]
    else:
        _, a, b = tableau(x, m)
    return prefix, tuple(tuple(map(float, row)) for row in a), tuple(map(float, b))


def advance(delta, h, dt, rule):
    t = dt[0, 0].item()
    if not (dt == t).all():
        raise ValueError("Expected a common duration per batch")
    prefix, a, b = scheme(t, rule)
    for _ in range(prefix):
        h = h + delta(h)
    increments = []

    def state(row):
        y = h
        for c, d in zip(row, increments, strict=True):
            if c:
                y = torch.add(y, d, alpha=c)
        return y

    for row in a:
        increments.append(delta(state(row)))
    return state(b), prefix + len(a)


def controls(seeds, count=128):
    base = torch.stack([paths.controls(count, 24, 1, 1_838_000_000 + 8 * s).float() for s in seeds])
    x = base.unsqueeze(1).repeat(1, len(TIMES), 1, 1, 1)
    x[..., 2] = torch.tensor([t * STEP for t in TIMES])[:, None, None]
    return x


def targets(name, controls):
    x = controls.flatten(0, 2).double()

    def simulate(steps):
        if name == "duffing":
            return structured.duffing(x, substeps=steps)
        return paths.observe(name, x, substeps=steps)

    if name in ("cascade", "oscillator"):
        y = simulate(1)
        check = paths.observe(name, paths.subdivide(x, 2))[:, 1::2]
        steps = 0
    else:
        steps = 128
        check = simulate(steps)
        while True:
            steps *= 2
            y = simulate(steps)
            if (check - y).abs().max() <= 1e-5:
                break
            if steps >= 1024:
                raise ArithmeticError("Integrator error")
            check = y
    error = (check - y).abs()
    if not torch.isfinite(y).all() or not (error <= 1e-5).all():
        raise ArithmeticError("Unverified grid")
    dims = (*controls.shape[:-1], 1)
    return y.reshape(dims), error.reshape(dims), steps


def contrasts(rows):
    table = {(r["task"], r["model"], int(r["seed"]), r["rule"], float(r["time"])): r for r in rows}
    config = json.loads((OUT / PARENT / "report/study.json").read_text())["config"]
    tasks, seeds = config["tasks"], config["seeds"]
    expected = {
        (t, m, s, r, q)
        for t in tasks
        for m in MODELS
        for s in seeds
        for q in TIMES
        for r in (("unit",) if q == 1 else RULES)
    }
    if set(table) != expected or len(rows) != len(expected) or len(seeds) != 12:
        raise ValueError("Wrong score inventory")
    tests, pairs = [], []
    for task in tasks:
        for model in ("gru", "liquid"):
            for control in ("blend", "repeat4", "newton"):
                spec = dict(task=task, model=model, control=control)
                block = []
                for seed in seeds:

                    def get(rule, t):
                        return table[task, model, seed, rule, t]

                    qualified = str(get("unit", 1)["qualified"]) == "True"
                    vals = [get(rule, t) for rule in (control, "staged") for t in TIMES[1:]]
                    finite = all(
                        str(r["finite"]) == "True" and math.isfinite(float(r["rmse"])) for r in vals
                    )
                    row = dict(**spec, seed=seed, qualified=qualified, finite=finite)
                    if finite:
                        for t, key in zip(
                            TIMES[1:], ("mild", "benefit", "far", "last"), strict=True
                        ):
                            c, y = get(control, t), get("staged", t)
                            row[key] = float(c["rmse"]) - float(y["rmse"])
                            if t == 2.5:
                                row.update(
                                    baseline=float(c["rmse"]),
                                    candidate=float(y["rmse"]),
                                    zero=float(y["zero"]),
                                )
                    block.append(row)
                pairs.extend(block)
                test = dict(
                    **spec,
                    p=1.0,
                    qualified=sum(r["qualified"] for r in block),
                    finite=sum(r["finite"] for r in block),
                )
                if test["finite"] == 12:
                    test.update(effect([r["benefit"] for r in block]))
                    for field in ("mild", "baseline", "candidate", "zero", "far", "last"):
                        test[field] = fmean(r[field] for r in block)
                tests.append(test)
    holm(tests)
    for r in tests:
        r["passes"] = (
            r["qualified"] == r["finite"] == 12
            and r["p_holm"] < 0.05
            and r["low"] > 0
            and r["mild"] >= 0
            and r["candidate"] <= 0.9 * min(r["baseline"], r["zero"])
        )
    return tests, pairs


def analyze():
    with (DEST / "scores.csv").open() as f:
        rows = list(csv.DictReader(f))
    tests, pairs = contrasts(rows)
    write_csv(DEST / "contrasts.csv", tests)
    write_csv(DEST / "pairs.csv", pairs)
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["task"], r["model"], r["rule"], float(r["time"])].append(r)
    summary = []
    for (task, model, rule, t), g in grouped.items():
        counts = {int(r["calls"]) for r in g}
        if len(counts) != 1 or len(g) != 12:
            raise ValueError("Inconsistent costs or seeds")
        valid = sum(r["finite"] == "True" for r in g)
        stats = {
            key: fmean(float(r[key]) for r in g) if valid == 12 else None
            for key in ("rmse", "zero", "terminal", "seconds")
        }
        summary.append(
            dict(
                task=task,
                model=model,
                rule=rule,
                time=t,
                calls=counts.pop(),
                valid=valid,
                qualified=sum(r["qualified"] == "True" for r in g),
                **stats,
            )
        )
    write_csv(DEST / "summary.csv", summary)
    print(
        len(rows), "scores,", sum(r["passes"] for r in tests), "of", len(tests), "pass", flush=True
    )


@torch.inference_mode()
def run():
    configure()
    root, meta, records, previous = load_resumed(PARENT)
    if previous:
        raise ValueError("Unresolved attempts")
    cfg = meta["config"]
    raw = ROOT / "results/local/multiples/raw"
    raw.mkdir(parents=True, exist_ok=False)
    DEST.mkdir(exist_ok=True)
    x = controls(cfg["seeds"])
    rows, checks = [], []
    for task in cfg["tasks"]:
        y, diff, steps = targets(task.removeprefix("fixed_"), x)
        np.savez_compressed(raw / (task + ".npz"), x=x.numpy(), y=y.numpy(), diff=diff.numpy())
        for i, seed in enumerate(cfg["seeds"]):
            for j, t in enumerate(TIMES):
                checks.append(
                    dict(
                        task=task,
                        seed=seed,
                        time=t,
                        steps=steps,
                        max_abs=diff[i, j].max().item(),
                        actual=(x[i, j, 0, 0, 2] / STEP).item(),
                    )
                )
            for model in MODELS:
                key = f"{task}/{seed}/{model}"
                net = build_model(task, cfg["models"][model], cfg["training"]["width"]).eval()
                fit = root / "trials" / key / "attempt-001"
                net.load_state_dict(
                    torch.load(fit / "weights.pt", map_location="cpu", weights_only=True)
                )
                cell = net.cell
                outputs = {}
                for j, t in enumerate(TIMES):
                    target = y[i, j].numpy()
                    zero = rms(target)
                    for rule in ("unit",) if t == 1 else RULES:
                        net.cell = offgrid.Intervals(cell, rule).eval()
                        start = time.perf_counter()
                        v = net(x[i, j]).numpy()
                        elapsed = time.perf_counter() - start
                        calls = net.cell.calls / (x.shape[2] * x.shape[3])
                        assert calls.is_integer()
                        outputs[f"{rule}_{j}"] = v
                        err = v - target
                        finite = bool(np.isfinite(err).all())
                        score = rms(err) if finite else None
                        if t == 1:
                            qualified = bool(
                                records[key]["id_ok"] and finite and score < 0.5 * zero
                            )
                        rows.append(
                            dict(
                                task=task,
                                model=model,
                                seed=seed,
                                rule=rule,
                                time=t,
                                qualified=qualified,
                                finite=finite,
                                rmse=score,
                                zero=zero,
                                relative=score / zero if finite else None,
                                terminal=rms(err[:, -1]) if finite else None,
                                peak=float(np.abs(v).max()) if finite else None,
                                calls=int(calls),
                                seconds=elapsed,
                            )
                        )
                np.savez_compressed(raw / f"{task}-{seed}-{model}.npz", **outputs)
            print(task, seed, flush=True)
    write_csv(DEST / "scores.csv", rows)
    write_csv(DEST / "integrator.csv", checks)
    analyze()
    sources = [
        Path(__file__),
        ROOT / "notes/multiples.md",
        ROOT / "scripts/offgrid_scores.py",
        ROOT / "scripts/alias_scores.py",
        ROOT / "scripts/resumed_study.py",
        *(ROOT / "offgrid").glob("*.py"),
    ]
    write_json(
        DEST / "manifest.json",
        dict(
            study=meta["identity"],
            replay=file_hash(OUT / PARENT / "replay.json"),
            sources={str(p.relative_to(ROOT)): file_hash(p) for p in sources},
            files={p.name: file_hash(p) for p in DEST.glob("*.csv")}
            | {"raw/" + p.name: file_hash(p) for p in raw.glob("*.npz")},
        ),
    )


if __name__ == "__main__":
    with installed(), patch.object(offgrid, "advance", advance):
        run()
