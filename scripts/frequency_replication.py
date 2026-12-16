"""Effect of allocating the last third of labels to different durations."""

import argparse
import csv
import json
import platform
import time
from itertools import product
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import binomtest, t

from harness.storage import require
from scripts import frequency_pilot as fp
from scripts.compare import holm, write_csv
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import configure, file_hash, write_json

NAME = "frequency_replication"
SEEDS = range(42001, 42129)
REF = "two_thirds"
METRICS = ("mse", "sign_mse", "response")
SOURCES = (
    "notes/frequency_pilot.md",
    "notes/frequency_replication.md",
    "notes/frequency_design.md",
    "scripts/frequency_pilot.py",
    "scripts/conjugate_model.py",
    "scripts/clock_experiment.py",
    "scripts/compare.py",
    "signed/__init__.py",
)


def check_blind(raw):
    for d, name in enumerate(fp.DESIGNS):
        for j in fp.FREQUENCIES:
            if fp.blind(raw[name + "_spacing"], j):
                a = raw[name + "_labels"]
                np.testing.assert_array_equal(a[1], a[j + 1])
                for key in ("params", "picks"):
                    np.testing.assert_array_equal(raw[key][d, 0], raw[key][d, j])


def compare(average):
    contrasts = []
    for model in ("either", "all"):
        for design in fp.DESIGNS:
            if design == REF:
                continue
            if model == "either":
                a, b = REF, design
                laws = [1, 2]
            else:
                a, b = design, REF
                laws = [3]
            candidate, control = [
                np.mean([average[law, d, model] for law in laws], axis=0) for d in (a, b)
            ]
            delta = control - candidate
            wins, losses = int((delta > 0).sum()), int((delta < 0).sum())
            count = wins + losses
            p = binomtest(wins, count, alternative="greater").pvalue if count else 1.0
            gain = delta.mean() / control.mean() if control.mean() else 0.0
            half = t.ppf(0.975, len(delta) - 1) * delta.std(ddof=1) / np.sqrt(len(delta))
            contrasts.append(
                dict(
                    model=model,
                    design=a,
                    other=b,
                    candidate=candidate.mean(),
                    baseline=control.mean(),
                    mean=delta.mean(),
                    low=delta.mean() - half,
                    high=delta.mean() + half,
                    gain=gain,
                    wins=wins,
                    losses=losses,
                    ties=len(delta) - count,
                    p=p,
                )
            )
    holm(contrasts)
    for r in contrasts:
        r["pass"] = bool(r["p_holm"] <= 0.05 and r["gain"] >= 0.10 and 2 * r["wins"] > len(SEEDS))
    return contrasts


def summarize(rows):
    keys = list(product(fp.LAWS, fp.DESIGNS, fp.MODELS))
    expected = product(SEEDS, fp.LENGTHS, keys)
    require(len(rows) == len(SEEDS) * len(fp.LENGTHS) * len(keys), "Wrong trial count")
    for r, (s, n, k) in zip(rows, expected, strict=True):
        require(
            (r["seed"], r["n"], r["law"], r["design"], r["model"]) == (s, n, *k),
            "Missing, duplicate or reordered score",
        )
    shape = (len(SEEDS), len(fp.LENGTHS), len(keys))
    choices = np.array([r["choice"] for r in rows]).reshape(shape)
    require(
        (choices == choices[:, :1]).all() and np.isin(choices, fp.LAWS).all(), "Leaking selection"
    )
    selection = [
        dict(law=law, design=d, model=m, choice=j, count=int((choices[:, 0, i] == j).sum()))
        for i, (law, d, m) in enumerate(keys)
        if m in ("either", "all")
        for j in fp.LAWS
    ]
    records = []
    for metric in METRICS:
        data = np.array([r[metric] for r in rows]).reshape(shape)
        require(np.isfinite(data).all() and data.min() >= 0, "Invalid score")
        summary = np.concatenate((data[:, :12].mean(1, keepdims=True), data), axis=1)
        avg = summary.mean(0)
        half = t.ppf(0.975, len(SEEDS) - 1) * summary.std(0, ddof=1) / np.sqrt(len(SEEDS))
        if metric == "mse":
            contrasts = compare(dict(zip(keys, summary[:, 0].T, strict=True)))
        for i, span in enumerate(("period", *fp.LENGTHS)):
            for k, (law, d, m) in enumerate(keys):
                a, h = avg[i, k], half[i, k]
                records.append(
                    dict(
                        metric=metric,
                        n=span,
                        law=law,
                        design=d,
                        model=m,
                        mean=a,
                        low=a - h,
                        high=a + h,
                    )
                )
    return records, selection, contrasts


def run(replay):
    configure()
    private = ROOT / "results/local" / NAME / "raw"
    out = OUT / NAME
    files = {}
    meta = dict(source=file_hash(Path(__file__)), sources={k: file_hash(ROOT / k) for k in SOURCES})
    if replay:
        man = json.loads((out / "manifest.json").read_text())
        require(all(man[k] == v for k, v in meta.items()), "Changed study sources")
        expected = man["files"]
    else:
        require(not out.exists(), "Existing study")
        private.mkdir(parents=True)
    fits, rows = [], []
    for seed in SEEDS:
        started = time.perf_counter()
        block, scores, raw = fp.experiment(seed)
        check_blind(raw)
        dt = time.perf_counter() - started
        fits.extend(r | dict(draw_seconds=dt) for r in block)
        rows.extend(scores)
        path = private / f"{seed}.npz"
        key = "raw/" + path.name
        if replay:
            require(file_hash(path) == expected[key], "Changed training or query data")
            with np.load(path, allow_pickle=False) as saved:
                require(set(raw) == set(saved.files), "Different keys")
                for k, v in raw.items():
                    np.testing.assert_array_equal(saved[k], v, strict=True)
        else:
            with path.open("xb") as f:
                np.savez(f, **raw)
            files[key] = file_hash(path)
        print(seed, len(rows), sum(r["status"] != 0 for r in block), round(dt, 3), flush=True)
    intervals, selection, tests = summarize(rows)
    if not replay:
        out.mkdir()
    for name, data in (
        ("fits", fits),
        ("scores", rows),
        ("intervals", intervals),
        ("choices", selection),
        ("comparisons", tests),
    ):
        path = out / (name + ".csv")
        if replay:
            require(file_hash(path) == expected[path.name], "Changed scores")
            with path.open() as f:
                for record, r in zip(csv.DictReader(f), data, strict=True):
                    require(
                        all(str(v) == record[k] for k, v in r.items() if k != "draw_seconds"),
                        "Changed result",
                    )
        else:
            write_csv(path, data)
            files[path.name] = file_hash(path)
    if not replay:
        write_json(
            out / "manifest.json",
            dict(
                **meta,
                files=files,
                python=platform.python_version(),
                numpy=np.__version__,
                scipy=scipy.__version__,
                device="cpu",
            ),
        )
    print(len(fits), len(rows), len(intervals), len(selection), len(tests), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    run(parser.parse_args().replay)
