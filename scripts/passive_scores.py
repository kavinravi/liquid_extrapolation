"""Passive calibration on the stored single-duration training records."""

import argparse
import csv
import json
import time

import numpy as np
import scipy

from harness.storage import open_bank, require
from passive import linear, predict, recover
from pulses.systems import C, H, LAWS
from scripts.compare import write_csv
from scripts.exposure_scores import rms, score
from scripts.sweep_summary import OUT
from src.pilot import ROOT, environment
from study.run import configure, file_hash, utc, write_json

LOCAL = ROOT / "results/local"


def cases(total):
    for n in (128, 512, 2048, 8192, total):
        yield "profile", n
    for model in ("known", "first", "linear"):
        yield model, total


def inputs(pilot, task, seed):
    if pilot:
        data = json.loads((OUT / "exposure_pilot/paired_banks.json").read_text())
        root = LOCAL / "exposure_pilot"
        digest = data["banks"][f"{task}/{seed}"]
    else:
        root = LOCAL / "passive_inputs"
        digest = json.loads((root / f"{task}-{seed}.json").read_text())
    bank = open_bank(root, digest)
    (x, y) = bank.pop("train")
    require(np.all(x[..., 1].numpy() == H) and x.shape[1] == 24, "Unexpected training schedule")
    return bank, x[..., 0].numpy(), y[..., 0].numpy(), {k: v["key"] for k, v in digest.items()}


def evaluate(u, y, bank, model, law, paths):
    start = time.perf_counter()
    if model == "linear":
        fit = linear(u, y, H)
    else:
        fit = recover(u, y, H, gain=C if model == "known" else None, extend=model != "first")
    elapsed = time.perf_counter() - start
    paths.update(fit)
    start = time.perf_counter()
    pred = {k: predict(fit, a.numpy())[..., None] for k, (a, _) in bank.items()}
    infer = time.perf_counter() - start
    paths.update({"prediction_" + k: v for k, v in pred.items()})
    stats = score(bank, pred, paths)
    grid = np.linspace(-2, 2, 8193)
    err = abs(np.interp(grid, fit["grid"], fit["field"]) - LAWS[law](grid))
    lo, hi = fit.get("support", (-2, 2))
    trace = fit["trace"]
    return dict(
        seconds=elapsed,
        predict_seconds=infer,
        calls=len(trace),
        rejected=int((~np.isfinite(trace[:, -1])).sum()),
        gain=fit["gain"],
        gain_error=abs(fit["gain"] - C),
        coefficients=2 if model == "linear" else len(fit["field"]) - 1 + int(model != "known"),
        left=lo,
        right=hi,
        inside=err[abs(grid) <= 1].max(),
        full=err.max(),
        id_ok=stats["id"] < 0.5 * rms(bank["id"][1].numpy()),
        **stats,
    )


def compare(folder, upstream):
    def read(path):
        with path.open() as f:
            records = list(csv.DictReader(f))
        keys = {(r["task"], r["seed"], r["split"]): r["key"] for r in records}
        require(len(keys) == len(records) > 0, "Duplicate or missing bank keys")
        return keys

    keys = read(folder / "banks.csv")
    require(keys == read(upstream / "scores.csv"), "Different inputs or targets")
    print("Matched", len(keys), "input and target pairs")


def run(cohort):
    configure()
    pilot = cohort == "pilot"
    root = LOCAL / ("passive_" + cohort)
    config = f"configs/exposure_{cohort}.json"
    cfg = json.loads((ROOT / config).read_text())
    total = cfg["training"]["batch_size"] * cfg["training"]["steps"]
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=False)
    env = environment("cpu") | dict(precision="float64", scipy=scipy.__version__)
    rows, banks = [], []
    for task in cfg["tasks"]:
        law = task.removeprefix("exposure_")
        for seed in cfg["seeds"]:
            bank, u, y, keys = inputs(pilot, task, seed)
            require(len(u) == total and len(keys) == 9, "Incorrect bank size")
            for split, key in sorted(keys.items()):
                banks.append(dict(task=task, seed=seed, split=split, key=key))
            for model, n in cases(total):
                tags = dict(task=task, seed=seed, model=model, histories=n, tokens=n * 24)
                paths = {}
                try:
                    stats = evaluate(u[:n], y[:n], bank, model, law, paths)
                    row = dict(**tags, status="ok", **stats)
                except (ValueError, ArithmeticError) as e:
                    row = dict(**tags, status="failed", failure=str(e))
                rows.append(row)
                np.savez_compressed(raw / f"{task}-{seed}-{model}-{n}.npz", **paths)
                print(
                    utc(),
                    task,
                    seed,
                    model,
                    n,
                    row["status"],
                    row.get("four", row.get("failure")),
                    flush=True,
                )
            write_csv(root / "scores.csv", rows)
    write_csv(root / "banks.csv", banks)
    scripts = (
        config,
        "notes/passive_method.md",
        "scripts/passive_scores.py",
        "scripts/passive_banks.py",
        "scripts/exposure_scores.py",
        "passive/__init__.py",
        "pulses/__init__.py",
        "pulses/systems.py",
        "volume/diagnostics.py",
        "exposure/__init__.py",
        "volume/__init__.py",
        "scripts/clock_witness.py",
    )
    write_json(
        root / "manifest.json",
        dict(
            environment=env,
            ended=utc(),
            sources={p: file_hash(ROOT / p) for p in scripts},
            files={
                str(p.relative_to(root)): file_hash(p)
                for p in sorted(root.rglob("*"))
                if p.is_file()
            },
        ),
    )
    if pilot:
        compare(root, OUT / "exposure_pilot_banks")
    print(len(rows), "fits,", sum(r["status"] != "ok" for r in rows), "failures")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=("pilot", "replication"))
    run(**vars(parser.parse_args()))
