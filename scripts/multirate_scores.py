"""Score forecasts only after checking the complete sealed inventory."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np

from multirate import RECORDS, rows
from scripts.alias_scores import rms
from scripts.compare import effect, holm, write_csv
from scripts.multirate_forecast import DEST, REPLAY, lock
from src.pilot import ROOT
from study.run import file_hash, write_json


def groups(times, stride):
    phase = times % stride
    yield "missing", phase != 0, 0
    yield "earlier", (phase != 0) & (times > times[0]), 1
    for j in range(stride):
        yield f"phase{j}", phase == j, 0


def scores(info, pred, y, times, k):
    for rule in pred:
        if rule == "validation":
            continue
        p = pred[rule]
        if p.shape != times.shape or not np.isfinite(p).all():
            raise ValueError("Invalid prediction")
        for split, mask, lag in groups(times, k):
            err = p[mask] - y[times[mask] - times[0] - lag]
            if not len(err) or not np.isfinite(err).all():
                raise ValueError("Bad target or empty selection")
            yield dict(
                **info,
                rule=rule,
                split=split,
                n=len(err),
                rmse=rms(err),
                mae=np.abs(err).mean(),
                peak=np.abs(err).max(),
            )


def comparisons():
    for cell in ("gru", "liquid"):
        yield "fine_" + cell, "block_" + cell, "shift"
        yield "block_" + cell, "block_" + cell, "linear"
    for level in ("fine_", "block_"):
        yield level + "liquid", level + "gru", "shift"


def analyze(records, seeds):
    table, grouped = {}, defaultdict(list)
    for r in records:
        if r["chosen"] != "True":
            continue
        key = r["task"], r["model"], r["rule"], r["split"]
        uid = (*key, int(r["seed"]))
        if uid in table:
            raise ValueError("Duplicate selection")
        table[uid] = r
        grouped[key].append(r)
    summary = []
    for (task, model, rule, split), g in grouped.items():
        if {int(r["seed"]) for r in g} != (set(seeds) if g[0]["seed"] != "0" else {0}):
            raise ValueError("Inconsistent seed set")
        summary.append(
            dict(
                task=task,
                model=model,
                rule=rule,
                split=split,
                targets=g[0]["n"],
                fits=len(g),
                qualified=sum(r["qualified"] == "True" for r in g),
                validation=fmean(float(r["validation_rmse"]) for r in g),
                rmse=fmean(r["rmse"] for r in g),
                worst=max(r["rmse"] for r in g),
                mae=fmean(r["mae"] for r in g),
            )
        )
    tests, pairs = [], []
    for task in sorted({r["task"] for r in summary}):
        k = int(task.split("_")[-1])
        mean = table[task, "mean", "shift", "missing", 0]["rmse"]
        for candidate, control, rule in comparisons():
            tags = dict(task=task, model=candidate, control=control, rule=rule)
            entries = []
            shifts = ["earlier"] + [f"phase{i}" for i in range(1, k)]
            for s in seeds:
                a = table[task, candidate, "shift", "missing", s]
                b = table[task, control, rule, "missing", s]
                diff = {
                    key: table[task, control, rule, key, s]["rmse"]
                    - table[task, candidate, "shift", key, s]["rmse"]
                    for key in shifts
                }
                row = dict(
                    **tags,
                    seed=s,
                    candidate=a["rmse"],
                    baseline=b["rmse"],
                    benefit=b["rmse"] - a["rmse"],
                    qualified=a["qualified"] == b["qualified"] == "True",
                    **diff,
                )
                entries.append(row)
                pairs.append(row)
            tests.append(
                dict(
                    **tags,
                    **effect([r["benefit"] for r in entries]),
                    candidate=fmean(r["candidate"] for r in entries),
                    baseline=fmean(r["baseline"] for r in entries),
                    mean_reference=mean,
                    qualified=sum(r["qualified"] for r in entries),
                    worst_shift=min(fmean(r[key] for r in entries) for key in shifts),
                )
            )
    holm(tests)
    for r in tests:
        r["passes"] = bool(
            r["qualified"] == 12
            and r["low"] > 0
            and r["p_holm"] < 0.05
            and r["worst_shift"] >= 0
            and r["candidate"] <= 0.9 * min(r["baseline"], r["mean_reference"])
        )
    return summary, tests, pairs


def run():
    manifest = DEST / "manifest.json"
    meta = json.loads(manifest.read_text())
    if meta["archives"] != json.loads(json.dumps(RECORDS)) or meta["replay"] != file_hash(REPLAY):
        raise ValueError("Changed dataset or replay")
    for root, items in ((DEST, meta["files"]), (ROOT, meta["sources"])):
        for name, sha in items.items():
            if not (root / name).resolve().is_relative_to(root) or file_hash(root / name) != sha:
                raise ValueError(f"Broken forecast lock on {name}")
    with (DEST / "inventory.csv").open() as f:
        inventory = list(csv.DictReader(f))
    seeds = sorted({int(r["seed"]) for r in inventory} - {0})
    recorded = {r["file"] for r in inventory}
    if (
        len(inventory) != 452
        or len(recorded) != 452
        or len(seeds) != 12
        or any(Path(f).name != f or "raw/" + f not in meta["files"] for f in recorded)
    ):
        raise ValueError("Wrong inventory")
    out = DEST.parent / "multirate_scores"
    out.mkdir(exist_ok=False)
    sha = file_hash(manifest)
    write_json(out / "started.json", dict(forecasts=sha, source=file_hash(Path(__file__))))
    test = {}
    for name, (n, _) in RECORDS.items():
        start = 4 * n // 5 + 1
        test[name] = np.array([float(row[-1]) for row in rows(name)[start:]])
    np.savez_compressed(out / "measurements.npz", **test)
    records = []
    for r in inventory:
        _, name, k = r["task"].split("_")
        n = RECORDS[name][0]
        times = np.arange(4 * n // 5 + 1, n)
        with np.load(DEST / "raw" / r["file"]) as pred:
            records.extend(scores(r, pred, test[name], times, int(k)))
    summary, tests, pairs = analyze(records, seeds)
    if len(records) != 5140 or len(tests) != 24 or len(pairs) != 288:
        raise ArithmeticError("Unexpected comparison size")
    for file, data in (
        ("scores", records),
        ("summary", summary),
        ("contrasts", tests),
        ("pairs", pairs),
    ):
        write_csv(out / f"{file}.csv", data)
    lock(out, forecasts=sha, sources={"scripts/multirate_scores.py": file_hash(Path(__file__))})
    print(len(records), "scores,", sum(r["passes"] for r in tests), "of 24 comparisons passed")


if __name__ == "__main__":
    run()
