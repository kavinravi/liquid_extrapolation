"""Separate recalibration on the exact inputs and labels of the endpoint-mass failures."""

import csv
import json
import traceback

import numpy as np

from harness.storage import require
from scripts.compare import write_csv
from scripts.rearrangement import DEST, GRIDS, TESTS, trials
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import configure, file_hash, utc, write_json


def run():
    configure()
    root = DEST.with_name("atom_retry")
    (root / "raw").mkdir(parents=True)
    source = OUT / "rearrangement/manifest.json"
    original = json.loads(source.read_text())
    require(
        original["sources"]["passive/__init__.py"] != file_hash(ROOT / "passive/__init__.py"),
        "No revised estimator",
    )

    def verified(name):
        path = DEST / name
        require(original["files"][name] == file_hash(path), f"Changed input {name}")
        return path

    with verified("scores.csv").open() as f:
        cases = [
            row
            for row in csv.DictReader(f)
            if row["policy"] == "atoms" and row["status"] == "failed"
        ]
    results = []
    for prior in cases:
        law = prior["law"]
        key = f"{prior['seed']}-{prior['histories']}-atoms.npz"
        with np.load(verified(f"raw/commands-{key}")) as f:
            u = f["u"]
        with np.load(verified(f"raw/{law}-{key}")) as f:
            y = f["y"]
        with np.load(verified(f"raw/{law}.npz")) as f:
            bank = {k: (f[k + "_x"], f[k + "_y"]) for k in TESTS}
            targets = {n: f[f"speed_{n}"] for n in GRIDS}
        raw = {}
        row = {k: prior[k] for k in ("law", "policy", "seed", "histories", "source")}
        try:
            row.update(status="ok", **trials(u, y, bank, law, targets, raw))
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            row.update(status="failed", failure=repr(exc))
            raw["exception"] = traceback.format_exc()
        results.append(row)
        np.savez_compressed(root / "raw" / (law + "-" + key), **raw)
        print(law, key, row["status"], row.get("failure", ""), flush=True)
    write_csv(root / "scores.csv", results)
    paths = [
        "passive/__init__.py",
        "scripts/atom_retry.py",
        "scripts/rearrangement.py",
        "results/sweeps/rearrangement/manifest.json",
    ]
    write_json(
        root / "manifest.json",
        dict(
            study=original["study"],
            ended=utc(),
            sources={s: file_hash(ROOT / s) for s in paths},
            files={
                str(p.relative_to(root)): file_hash(p)
                for p in sorted(root.rglob("*"))
                if p.is_file()
            },
        ),
    )
    print(len(results), "retries,", sum(r["status"] == "failed" for r in results), "failures")


if __name__ == "__main__":
    run()
