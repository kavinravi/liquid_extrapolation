"""Fixed-design Monte Carlo check of transition and derivative losses."""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, t

from harness.storage import require
from scripts import flow_noise as sim
from scripts.compare import holm, write_csv
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import configure, file_hash, write_json

NAME = "flow_replication"
SEEDS = range(43001, 43513)
FIELDS = ("n", "design", "law", "mode", "method", "cutoff_rule", "cut")
SOURCES = (
    "notes/flow_replication.md",
    "notes/flow_noise.md",
    "scripts/flow_noise.py",
    "scripts/flow_rates.py",
    "scripts/compare.py",
    "results/sweeps/flow_rates/optimal.csv",
    "results/sweeps/flow_rates/manifest.json",
)


def summarize(rows, index):
    require(len(rows) == 450 * len(SEEDS), "Missing score")
    columns = {
        k: np.array([r[k] for r in rows]).reshape(len(SEEDS), 450) for k in ("state", "velocity")
    }
    for v in columns.values():
        require(np.isfinite(v).all() and v.min() >= 0, "Invalid score")
    first = [tuple(r[k] for k in FIELDS) for r in rows[:450]]
    require(len(set(first)) == 450, "Duplicate columns")
    for i, r in enumerate(rows):
        require(
            r["seed"] == SEEDS[i // 450] and tuple(r[k] for k in FIELDS) == first[i % 450],
            "Unexpected score order or estimator",
        )
    means, check, paired = [], [], []
    nseed = len(SEEDS)
    t95 = t.ppf(0.975, nseed - 1)
    simultaneous = t.ppf(1 - 0.025 / 60, nseed - 1)
    for metric, data in columns.items():
        avg = data.mean(0)
        se = data.std(0, ddof=1) / np.sqrt(nseed)
        eligible = {}
        for i, key in enumerate(first):
            n, d, law, mode, method, rule, cut = key
            y = data[:, i]
            effect = dict(
                metric=metric, mean=avg[i], low=avg[i] - t95 * se[i], high=avg[i] + t95 * se[i]
            )
            info = dict(zip(FIELDS, key, strict=True)) | effect
            means.append(info)
            if law == rule == metric and method == "moment":
                pred = index[n, d, metric]
                require(
                    int(pred[metric + "_mode"]) == mode and int(pred["cut"]) == cut,
                    "Incorrect theoretical comparison",
                )
                expected = float(pred[metric])
                half = simultaneous * se[i]
                check.append(
                    info
                    | dict(
                        expected=expected,
                        ratio=avg[i] / expected,
                        simultaneous_low=avg[i] - half,
                        simultaneous_high=avg[i] + half,
                        covered=abs(avg[i] - expected) <= half,
                    )
                )
            if (
                n == sim.BUDGETS[-1]
                and law == "mixed"
                and (method == "ridge" or (method == "moment" and rule == metric))
            ):
                eligible[d, method] = y
        for (design, method), y in eligible.items():
            if design == "velocity_3":
                np.testing.assert_array_equal(y, eligible["state_3", method])
                continue
            if design == "uniform":
                continue
            base = eligible["uniform", method]
            difference = base - y
            delta = difference.mean()
            half = t95 * difference.std(ddof=1) / np.sqrt(nseed)
            wins, losses = int((difference > 0).sum()), int((difference < 0).sum())
            p = binomtest(wins, wins + losses).pvalue if wins + losses else 1.0
            paired.append(
                dict(
                    metric=metric,
                    method=method,
                    design=design,
                    mean=y.mean(),
                    baseline=base.mean(),
                    reduction=delta,
                    low=delta - half,
                    high=delta + half,
                    fraction=delta / base.mean(),
                    wins=wins,
                    losses=losses,
                    ties=nseed - wins - losses,
                    p=p,
                )
            )
    require((len(means), len(check), len(paired)) == (900, 60, 32), "Missing comparison")
    holm(paired)
    for r in paired:
        mark = "inconclusive"
        if r["p_holm"] <= 0.05:
            if r["low"] > 0 and r["fraction"] >= 0.10 and 2 * r["wins"] > nseed:
                mark = "better"
            if r["high"] < 0 and r["fraction"] <= -0.10 and 2 * r["losses"] > nseed:
                mark = "worse"
        r["decision"] = mark
    return dict(intervals=means, calibration=check, comparisons=paired)


def run(replay):
    configure()
    out = OUT / NAME
    private = ROOT / "results/local" / NAME / "raw"
    meta = dict(source=file_hash(Path(__file__)), sources={s: file_hash(ROOT / s) for s in SOURCES})
    if replay:
        man = json.loads((out / "manifest.json").read_text())
        require(all(v == man[k] for k, v in meta.items()), "Changed sources")
        expected = man["files"]
    else:
        require(not out.exists(), "Existing results")
        private.mkdir(parents=True)
    index = sim.settings()
    rows, files = [], {}
    for seed in SEEDS:
        start = time.perf_counter()
        block, raw = sim.experiment(seed, index, check=replay and seed in SEEDS[::64])
        rows.extend(block)
        p = private / f"{seed}.npz"
        key = "raw/" + p.name
        if replay:
            require(file_hash(p) == expected[key], "Changed private data")
            with np.load(p, allow_pickle=False) as f:
                require(set(f.files) == set(raw), "Unexpected payload")
                for k, v in raw.items():
                    np.testing.assert_array_equal(v, f[k], strict=True)
        else:
            with p.open("xb") as f:
                np.savez(f, **raw)
            files[key] = file_hash(p)
        print(seed, len(rows), round(time.perf_counter() - start, 3), flush=True)
    tables = dict(scores=rows, **summarize(rows, index))
    if not replay:
        out.mkdir()
    for name, data in tables.items():
        p = out / (name + ".csv")
        if replay:
            require(file_hash(p) == expected[p.name], "Changed scores")
            with p.open() as f:
                for r, saved in zip(data, csv.DictReader(f), strict=True):
                    require(
                        all(str(v) == saved[k] for k, v in r.items() if k != "solve_seconds"),
                        "Different summary or score",
                    )
        else:
            write_csv(p, data)
            files[p.name] = file_hash(p)
    if not replay:
        write_json(out / "manifest.json", dict(**meta, files=files))
    print({k: len(v) for k, v in tables.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    run(parser.parse_args().replay)
