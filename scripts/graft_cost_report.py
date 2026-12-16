"""Verify every randomized round against the frozen study and pool timing across seeds."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import fmean, median

from harness.plan import assignment
from harness.storage import read_manifest, require
from scripts.compare import write_csv
from scripts.graft_cost import ARMS
from src.pilot import ROOT
from study.run import file_hash, write_json


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def validate(records, source):
    fits = read(source / "report" / "trials.csv")
    ids = {
        (int(r["seed"]), r["model"]): r["trial"]
        for r in fits
        if r["model"] in ARMS and r["status"] == "ok"
    }
    require(len(ids) == 168, "Missing trials")
    remaining = {(s, m, n, b) for s, m in ids for n in (1, 2, 3) for b in (1, 128)}
    scores = {}
    for r in records:
        s, m, n, b = int(r["seed"]), r["model"], int(r["folds"]), int(r["batch"])
        remaining.remove((s, m, n, b))
        require(
            ids[s, m] == r["trial"]
            and int(r["worker"]) == assignment("switching", s, 4),
            "Wrong trial",
        )
        v = [float(r["ms_" + str(i)]) for i in range(9)]
        require(
            all(0 < t < math.inf for t in v)
            and median(v[2:]) == float(r["ms"])
            and int(r["peak_bytes"]) > 0,
            "Invalid cost",
        )
        error = float(r["rmse"])
        require(
            0 <= error < math.inf and scores.setdefault((s, m, n), error) == error,
            "Inconsistent error",
        )
        require(
            all(0 <= float(r[k]) < 0.001 for k in ("cache_error", "batch_error")),
            "Large cache discrepancy",
        )
    require(not remaining, "Incomplete timing grid")


def merge(folder, source):
    records = []
    for worker in range(4):
        p = folder / f"worker-{worker}"
        rows = read(p / "timing.csv")
        for path in sorted(p.glob("*.json")):
            rec = json.loads(path.read_text())
            require(
                file_hash(path.with_suffix(".npz")) == rec["sha256"],
                "Prediction hash mismatch",
            )
            seed, model = path.stem.split("-", 1)
            records.extend(
                dict(
                    seed=int(seed),
                    model=model,
                    worker=worker,
                    trial=rec["trial"],
                    **row,
                )
                for row in rec["rows"]
            )
        saved = [
            {k: str(v) for k, v in r.items()} for r in records if r["worker"] == worker
        ]
        require(sorted(rows, key=str) == sorted(saved, key=str), "Changed worker table")
    validate(records, source)
    scores = folder / "scores.csv"
    require(
        not scores.exists() and not (folder / "manifest.json").exists(),
        "Refuse to overwrite",
    )
    write_csv(scores, records)
    write_json(
        folder / "manifest.json",
        dict(
            study=read_manifest(source)["identity"],
            sources={
                p: file_hash(ROOT / p)
                for p in (
                    "scripts/graft_cost.py",
                    "scripts/graft_cost_report.py",
                    "scripts/cached_cost.py",
                    "scripts/rollout_cost.py",
                    "notes/graft_timing.md",
                )
            },
            files={"scores.csv": file_hash(scores)},
            raw={
                str(p.relative_to(folder)): file_hash(p)
                for p in sorted(folder.glob("worker-*/*"))
            },
        ),
    )


def summarize():
    from scripts.sweep_summary import OUT

    root = OUT / "graft_timing"
    records = read(root / "scores.csv")
    validate(records, OUT / "graft_rep_high")
    fits = {(int(r["seed"]), r["model"]): r for r in read(OUT / "graft_fits.csv")}
    for r in records:
        n = int(r["folds"])
        if n != 2:
            ref = float(fits[int(r["seed"]), r["model"]]["dt2" if n == 1 else "fine"])
            require(
                abs(float(r["rmse"]) - ref) <= float(r["cache_error"]) + 1e-12,
                "Different physical endpoints",
            )
    means = []
    for m in ARMS:
        for n in (1, 2, 3):
            group = [r for r in records if r["model"] == m and int(r["folds"]) == n]
            means.append(
                dict(
                    model=m,
                    folds=n,
                    rmse=fmean(float(r["rmse"]) for r in group),
                    **{
                        f"ms_{b}": fmean(
                            float(r["ms"]) for r in group if int(r["batch"]) == b
                        )
                        for b in (1, 128)
                    },
                    peak_bytes=max(int(r["peak_bytes"]) for r in group),
                    **{
                        k: max(float(r[k]) for r in group)
                        for k in ("cache_error", "batch_error")
                    },
                )
            )
    write_csv(root / "means.csv", means)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--merge", type=Path, nargs=2, metavar=("OUTPUT", "STUDY"))
    args = parser.parse_args()
    if args.merge:
        merge(*args.merge)
    else:
        summarize()
