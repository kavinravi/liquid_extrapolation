"""Prespecified paired comparisons for the two switched oscillators."""

import argparse
import csv
import json
import math
from statistics import fmean, median

from scripts.compare import effect, holm, write_csv
from scripts.sweep_summary import OUT, index
from study.run import file_hash

CONTROLS = ("free", "free_nl", "shear", "stable", "gru", "liquid", "sq16")
TESTS = tuple((m, "free16") for m in CONTROLS) + (("turn_nl", "sq16"),)
DRIVEN = (
    ("gru", "odd_gru"),
    ("liquid", "odd_liquid"),
    ("raw_radial", "odd_radial"),
    ("raw_damped", "odd_damped"),
    ("odd_common", "odd_radial"),
    ("odd_linear", "odd_radial"),
    ("odd_gru", "odd_radial"),
    ("odd_liquid", "odd_radial"),
    ("odd_free", "odd_damped"),
    ("odd_damped", "odd_radial"),
    ("odd_gru", "odd_liquid"),
)
FIELDS = {
    "primary": ("pulse32", "terminal"),
    "early": ("pulse16", "terminal"),
    "late": ("pulse48", "terminal"),
    "reverse": ("reverse32", "terminal"),
    "long": ("long", "rmse"),
    "id": ("id", "rmse"),
}


def contrasts(data, tasks, seeds, tests=TESTS):
    if len(seeds) != 12 or len(set(seeds)) != 12:
        raise ValueError("Need 12 distinct systems")
    results, pairs = [], []
    for task in tasks:
        for base, model in tests:
            spec = dict(task=task, baseline=base, model=model)
            group = []
            for s in seeds:
                a, b = (data.get((task, s, m)) for m in (base, model))
                row = dict(**spec, seed=s, finite=bool(a and b), qualified=False, restarted=False)
                if a and b:
                    if any(a[k] != b[k] for k in ("zero", "long_zero")):
                        raise ValueError("Inconsistent reference scores")
                    row.update(
                        qualified=a["qualified"] and b["qualified"],
                        restarted=a["restarted"] or b["restarted"],
                        control=a["primary"],
                        candidate=b["primary"],
                        zero=a["zero"],
                        long_zero=a["long_zero"],
                        **{k: a[k] - b[k] for k in FIELDS},
                    )
                group.append(row)
            pairs.extend(group)
            r = dict(**spec, p=1.0)
            for k in ("finite", "qualified", "restarted"):
                r[k] = sum(x[k] for x in group)
            if r["finite"] == 12:
                r.update(effect([x["primary"] for x in group]))
                for k in ("control", "candidate", "zero", "long_zero", *FIELDS):
                    r[k] = fmean(x[k] for x in group)
                for k in ("control", "candidate"):
                    r[k + "_median"] = median(x[k] for x in group)
                    r[k + "_worst"] = max(x[k] for x in group)
            results.append(r)
    holm(results)
    for r in results:
        r["passes"] = bool(
            r["qualified"] == r["finite"] == 12
            and r["restarted"] == 0
            and r["candidate"] <= 0.90 * min(r["control"], r["zero"])
            and r["low"] > 0
            and r["p_holm"] < 0.05
            and min(r["early"], r["late"]) >= 0
            and r["reverse"] >= -0.001
            and r["long"] >= -0.02 * r["long_zero"]
        )
    return results, pairs


def run(name):
    out = OUT / name
    tests, expected = {
        "resonance_replication": (TESTS, 384),
        "driven_replication": (DRIVEN, 408),
    }[name]
    report = out / "report"
    study = index(report)
    if study["planned"] != expected or study["complete"] != study["replayed"]:
        raise ValueError("Wrong replication inventory")
    cfg = json.loads((report / "study.json").read_text())["config"]
    with (report / "metrics.csv").open() as f:
        score = {
            (r["task"], int(r["seed"]), r["model"], r["split"], r["metric"]): float(r["value"])
            for r in csv.DictReader(f)
            if r["status"] == "ok"
        }
    folder = OUT / (name + "_scores")
    manifest = json.loads((folder / "manifest.json").read_text())
    saved = folder / "scores.csv"
    if manifest["study"] != study["id"] or file_hash(saved) != manifest["files"]["scores.csv"]:
        raise ValueError("Unexpected paired diagnostic scores")
    with saved.open() as f:
        zeros = {
            (r["task"], int(r["seed"]), r["model"]): float(r["terminal_zero"])
            for r in csv.DictReader(f)
            if r["precision"] == "32" and r["split"] == "pulse32"
        }
    if len(zeros) != study["complete"] or any(
        not math.isfinite(v) or v <= 0 for v in zeros.values()
    ):
        raise ValueError("Invalid pulse score coverage")
    data = {}
    with (report / "trials.csv").open() as f:
        for r in csv.DictReader(f):
            if r["status"] != "ok":
                continue
            key = r["task"], int(r["seed"]), r["model"]
            data[key] = dict(
                qualified=r["id_ok"] == "True",
                restarted=int(r["attempt"]) > 1,
                zero=zeros[key],
                long_zero=score[*key, "long", "zero"],
                **{k: score[*key, *pair] for k, pair in FIELDS.items()},
            )
    results, pairs = contrasts(data, cfg["tasks"], cfg["seeds"], tests)
    write_csv(out / "contrasts.csv", results)
    write_csv(out / "contrast_seeds.csv", pairs)
    print(len(pairs), "pairs,", sum(r["passes"] for r in results), "of", len(results), "pass")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["resonance_replication", "driven_replication"])
    run(parser.parse_args().study)
