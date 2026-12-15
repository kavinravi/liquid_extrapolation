"""Verify and summarize all paired Silverbox comparisons, including divergent runs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from scripts.circuit_reference import METHODS
from scripts.compare import effect, holm, write_csv
from scripts.silver_transfer import DROP, GRID, Y_SCALE, scores, stitch
from study.run import file_hash

PAIRS = (
    ("liquid", "gru"),
    ("liquid", "swiglu"),
    ("two_stage", "gru"),
    ("nonlinear", "paired"),
    ("nonlinear", "point_gru"),
    ("square_integral", "square_local"),
    ("square_integral", "linear_integral"),
    ("square_integral", "nonlinear"),
    ("square_integral", "tcn"),
)


def compare(bank, seeds):
    results, pairs = [], []
    for model, control in PAIRS:
        group = []
        for seed in seeds:
            a, b = bank[model, str(seed), 0, "tail"], bank[control, str(seed), 0, "tail"]
            pa, pb = bank[model, str(seed), 0, "prefix"], bank[control, str(seed), 0, "prefix"]
            valid = all(r["finite"] for r in (a, b, pa, pb))
            group.append(
                dict(
                    model=model,
                    control=control,
                    seed=seed,
                    joint_id=a["id_ok"] and b["id_ok"],
                    valid=valid,
                    candidate=a["volts"],
                    reference=b["volts"],
                    benefit=b["volts"] - a["volts"] if valid else None,
                    prefix=pb["volts"] - pa["volts"] if valid else None,
                )
            )
        pairs.extend(group)
        row = dict(
            model=model,
            control=control,
            joint_id=sum(int(x["joint_id"]) for x in group),
            valid=sum(int(x["valid"]) for x in group),
            p=1.0,
        )
        if row["valid"] == len(seeds):
            row.update(effect([x["benefit"] for x in group]))
            for k in ("candidate", "reference", "prefix"):
                row[k] = np.mean([x[k] for x in group])
        results.append(row)
    holm(results)
    for r in results:
        r["passes"] = bool(
            r["valid"] == r["joint_id"] == len(seeds)
            and r["p_holm"] < 0.05
            and r["low"] > 0
            and r["benefit"] >= 0.1 * r["reference"]
            and r["prefix"] >= 0
        )
    return results, pairs


def summarize(bank, cfg, splits):
    rows = []
    for model in [*METHODS, *cfg["models"]]:
        seeds = ["fixed"] if model in METHODS else [str(s) for s in cfg["seeds"]]
        for length in GRID:
            for split in splits:
                group = [bank[model, s, length, split] for s in seeds]
                all_valid = all(r["finite"] for r in group)
                values = [r["volts"] for r in group]
                rows.append(
                    dict(
                        model=model,
                        length=length,
                        split=split,
                        n=len(seeds),
                        id_ok=sum(int(r["id_ok"]) for r in group) if model not in METHODS else None,
                        finite=sum(int(r["finite"]) for r in group),
                        mean=np.mean(values) if all_valid else None,
                        sd=np.std(values, ddof=1) if all_valid and len(seeds) > 1 else None,
                    )
                )
    return rows


def run(root, report, out):
    manifest = json.loads((root / "manifest.json").read_text())
    study = json.loads((report / "study.json").read_text())
    if study["identity"] != manifest["study"]:
        raise ValueError("Mismatched Silverbox study")
    for name, sha in manifest["sources"].items():
        if file_hash(Path(name)) != sha:
            raise ValueError(f"Review changed source {name}")
    if file_hash(report / "trials.csv") != study["files"]["trials.csv"]["sha256"]:
        raise ValueError("Altered training summary")
    for name, sha in manifest["files"].items():
        if file_hash(root / name) != sha:
            raise ValueError(f"Corrupt evaluation file {name}")
    with (report / "trials.csv").open() as f:
        trials = {
            (r["model"], r["seed"]): (r["trial"], r["id_ok"] == "True") for r in csv.DictReader(f)
        }
    trials.update({(m, "fixed"): ("deterministic", True) for m in METHODS})
    if any(f"raw/{m}-{s}.npz" not in manifest["files"] for m, s in trials):
        raise ValueError("Missing predictions")
    with np.load(root / "raw/measurements.npz", allow_pickle=False) as f:
        truth = {k: v[:, 1] for k, v in f.items()}
    expected = {"arrow", "multisine"} if manifest["official"] else {"development"}
    if set(truth) != expected:
        raise ValueError("Unexpected measurement split")
    bank = {}
    with (root / "scores.csv").open() as f:
        saved = iter(csv.DictReader(f))
        for (m, s), (trial, ok) in sorted(trials.items(), key=lambda item: item[0][1] != "fixed"):
            with np.load(root / f"raw/{m}-{s}.npz", allow_pickle=False) as arrays:
                for name, raw in truth.items():
                    for length in GRID:
                        y = stitch(arrays[f"{name}_{length}"], len(raw), length) * Y_SCALE
                        for stat in scores(y, raw[DROP:], name):
                            r = dict(model=m, seed=s, trial=trial, id_ok=ok, length=length, **stat)
                            row = next(saved)
                            if any(row[k] != ("" if v is None else str(v)) for k, v in r.items()):
                                raise ValueError(f"Score mismatch for {m}/{s}/{name}/{length}")
                            key = m, s, length, r["split"]
                            if key in bank:
                                raise ValueError("Duplicate measurement")
                            bank[key] = r
        if next(saved, None) is not None:
            raise ValueError("Extra measurements")
    splits = ["multisine", "arrow", "prefix", "tail"] if manifest["official"] else ["development"]
    rows = summarize(bank, study["config"], splits)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "summary.csv", rows)
    if manifest["official"]:
        results, pairs = compare(bank, study["config"]["seeds"])
        write_csv(out / "contrasts.csv", results)
        write_csv(out / "pairs.csv", pairs)
    print(len(bank), "scores verified", len(rows), "summary rows")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))
