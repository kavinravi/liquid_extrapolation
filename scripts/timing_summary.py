"""Rebuild both complete switching rollout timing tables from the recorded trials."""

import csv
import json
from itertools import product

import numpy as np

from harness.storage import require
from scripts.compare import effect, write_csv
from scripts.rollout_cost import ARMS
from scripts.sweep_summary import OUT
from study.run import file_hash


def read(folder):
    path = folder / "scores.csv"
    require(
        file_hash(path) == json.loads((folder / "manifest.json").read_text())["files"][path.name],
        "Timing scores changed",
    )
    with path.open() as f:
        rows = list(csv.DictReader(f))
    data = {(r["model"], int(r["folds"]), int(r["batch"]), int(r["seed"])): r for r in rows}
    require(len(data) == len(rows), "Repeated measurement")
    for r in rows:
        ms = np.array([float(r[f"ms_{i}"]) for i in range(9)])
        require(
            (ms > 0).all() and np.isfinite(ms).all() and np.median(ms[2:]) == float(r["ms"]),
            "Bad median",
        )
        require(0 <= float(r["check_max_abs"]) < 1e-5, "Timing trajectory mismatch")
    return data


def summarize():
    parent = OUT / "hybrid_sweep/report"
    seeds = json.loads((parent / "study.json").read_text())["config"]["seeds"]
    with (parent / "trials.csv").open() as f:
        trials = {
            (r["model"], int(r["seed"])): r["trial"]
            for r in csv.DictReader(f)
            if r["task"] == "switching"
        }
    original = read(OUT / "rollout_cost")
    cached = read(OUT / "cached_retry")
    groups = list(product(ARMS, [1, 2, 3], [1, 128]))
    expected = {(*key, s) for key in groups for s in seeds}
    require(
        len(seeds) == 12 and expected == original.keys() == cached.keys(), "Unmatched timing grid"
    )
    rows, paired = [], []
    for arm, n, batch in groups:
        tags = dict(model=arm, folds=n, batch=batch)
        raw = []
        for s in seeds:
            key = (arm, n, batch, s)
            p, q = original[key], cached[key]
            require(
                p["trial"] == q["trial"] == trials[arm, s] and p["weights"] == q["weights"],
                "Different checkpoint",
            )
            require(abs(float(p["rmse"]) - float(q["rmse"])) < 1e-5, "Different rollout")
            reference = cached["gru", n, batch, s]
            entry = dict(
                **tags,
                seed=s,
                trial=p["trial"],
                rmse=float(q["rmse"]),
                gain=float(reference["rmse"]) - float(q["rmse"]),
                prefix_ms=float(p["ms"]),
                cached_ms=float(q["ms"]),
                delta_ms=float(q["ms"]) - float(reference["ms"]),
                difference=float(q["check_max_abs"]),
            )
            paired.append(entry)
            raw.append(entry)
        stats = effect([r["gain"] for r in raw])
        rows.append(
            dict(
                **tags,
                rmse=np.mean([r["rmse"] for r in raw]),
                lower_than_gru=stats["wins"],
                gain=stats["benefit"],
                low=stats["low"],
                high=stats["high"],
                prefix_ms=np.median([r["prefix_ms"] for r in raw]),
                cached_ms=np.median([r["cached_ms"] for r in raw]),
                peak_bytes=max(int(cached[arm, n, batch, s]["peak_bytes"]) for s in seeds),
                max_change=max(r["difference"] for r in raw),
            )
        )
    return rows, paired


if __name__ == "__main__":
    rows, pairs = summarize()
    write_csv(OUT / "cached_retry/summary.csv", rows)
    write_csv(OUT / "cached_retry/pairs.csv", pairs)
    print(len(rows), "conditions", len(pairs), "seed results")
