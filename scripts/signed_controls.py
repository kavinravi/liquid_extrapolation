"""Pair the six sign-only controls to neural fits and summarize marginal intervals."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

from harness.storage import read_record, require
from scripts.compare import write_csv
from scripts.evidence_contrasts import pair, verified
from scripts.exposure_contrasts import load
from scripts.signed_reference import METHODS, SOURCE
from scripts.sweep_summary import OUT, index
from src.pilot import ROOT
from study.run import file_hash, write_json

REFERENCE = OUT / "signed_reference"
LOCAL = ROOT / "results/local" / SOURCE


def comparisons(models):
    for arm in (*models, *METHODS[1:]):
        yield "joint", arm
    for arm in ("plugin", "local_half", "corrected"):
        yield "weighted", arm


def check_inputs(table, trials):
    for key, trial in trials.items():
        task, arm, seed = key
        path = LOCAL / f"trials/{task}/{seed}/{arm}/attempt-001/record.json"
        record = read_record(path)
        require(
            record["trial"] == trial["trial"]
            and trial["attempt"] == "1"
            and {k: v["key"] for k, v in record["data"].items()} == table[task, seed],
            f"Different data or attempt for {key}",
        )


def interval(values):
    x = np.asarray(values, dtype=float)
    require(x.shape == (16,) and np.isfinite(x).all(), "Expected 16 matched values")
    h = t.ppf(0.975, 15) * x.std(ddof=1) / 4
    return dict(benefit=x.mean(), low=x.mean() - h, high=x.mean() + h)


def compute(cfg, data):
    seed_rows, intervals = [], []
    for task in cfg["tasks"]:
        for model, other in comparisons(cfg["models"]):
            tags = dict(task=task, model=model, control=other)
            block = []
            for seed in cfg["seeds"]:
                a, b = data[task, model, seed], data[task, other, seed]
                row = pair(a, b)
                block.append(row)
                seed_rows.append(tags | dict(seed=seed) | row)
            means = {
                k: np.mean([r[k] for r in block])
                for k in (
                    "candidate",
                    "baseline",
                    "id",
                    "mild",
                    "long",
                    "uneven",
                    "coarse",
                    "weak_sign_mse",
                )
            }
            intervals.append(
                tags
                | dict(
                    eligible=sum(
                        r["first"] and r["candidate_id"] and r["control_id"] for r in block
                    )
                )
                | means
                | interval([r["benefit"] for r in block])
            )
    require(len(intervals) == 204 and len(seed_rows) == 3264, "Different control set")
    return seed_rows, intervals


def run():
    cfg, trials = verified(SOURCE, 2496)
    identity = index(OUT / SOURCE / "report")["id"]
    refs = dict(load(REFERENCE, identity))
    bank = REFERENCE / "banks.csv"
    require(
        file_hash(bank)
        == json.loads((REFERENCE / "manifest.json").read_text())["files"]["banks.csv"],
        "Bad bank table",
    )
    with bank.open() as f:
        table = {(q.pop("task"), int(q.pop("seed"))): q for q in csv.DictReader(f)}
    require(
        len(table) == 96 and len(refs) == 576 and not trials.keys() & refs.keys(), "Invalid roster"
    )
    check_inputs(table, trials)
    pairs, intervals = compute(cfg, trials | refs)
    out = OUT / "signed_controls"
    out.mkdir()
    files = {}
    for name, rows in (("pairs", pairs), ("intervals", intervals)):
        path = out / f"{name}.csv"
        write_csv(path, rows)
        files[path.name] = file_hash(path)
    inputs = (
        "notes/signed_reference.md",
        "scripts/evidence_contrasts.py",
        "scripts/signed_reference.py",
        "results/sweeps/signed_reference/manifest.json",
        f"results/sweeps/{SOURCE}_scores/manifest.json",
    )
    write_json(
        out / "manifest.json",
        dict(
            study=identity,
            source=file_hash(Path(__file__)),
            files=files,
            sources={k: file_hash(ROOT / k) for k in inputs},
        ),
    )
    print(
        "Verified",
        len(table),
        "banks across",
        len(trials),
        "trials and",
        len(intervals),
        "paired intervals",
    )


if __name__ == "__main__":
    run()
