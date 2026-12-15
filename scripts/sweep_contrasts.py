"""Extra planned comparisons on the evaluator's audited, per-seed CSV exports."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from harness.report import paired
from scripts.compare import holm, write_csv


def comparisons(kind, tasks):
    if kind == "hybrid":
        for control in ("affine", "no_carry", "constant", "stack", "low_rank", "liquid", "gru"):
            yield "switching", "two_stage", control, control == "gru"
    elif kind == "placement":
        for task in tasks:
            for arm in ("gru", "liquid", "two_stage"):
                for slot in ("first", "both", "plain"):
                    yield task, arm + "_" + slot, arm + "_last", False
    elif kind == "clock":
        for task in tasks:
            for control in ("shear", "paired", "damped", "gru", "midpoint"):
                yield task, "nonlinear", control, control in ("gru", "midpoint")
    else:
        raise ValueError(kind)


def analyze(kind, report):
    study = json.loads((report / "study.json").read_text())
    cfg = study["config"]

    def read(name):
        with (report / (name + ".csv")).open() as f:
            for row in csv.DictReader(f):
                if row["study_id"] != study["identity"] or row["status"] != "ok":
                    raise ValueError("Expected one complete, audited study")
                yield row

    def key(row):
        return row["task"], int(row["seed"]), row["model"]

    trials = {key(r): r for r in read("trials")}
    if len(trials) != len(cfg["tasks"]) * len(cfg["models"]) * len(cfg["seeds"]) or any(
        "checkpoint" in arm for arm in cfg["models"].values()
    ):
        raise ValueError("Expected fresh fits for the complete grid")
    metrics = {(key(r), r["split"], r["metric"]): float(r["value"]) for r in read("metrics")}
    rows, individual = [], []
    for task, model, base, fine in comparisons(kind, cfg["tasks"]):
        main, mild, metric = {
            "switching": ("dt2", "dt1", "rollout"),
            "pendulum": ("k2", "k1", "rollout"),
            "register": ("gap2", "gap1", "final"),
        }.get(task, ("x8", "x3", "rmse"))
        baseline_metric = "fine_" + metric if fine else metric
        signs = 1 if task == "register" else -1
        tags = dict(
            task=task,
            model=model,
            baseline=base,
            grid="fine" if fine else "coarse",
            study=study["identity"],
        )
        entries = []
        for seed in cfg["seeds"]:
            a, b = (task, seed, model), (task, seed, base)
            candidate = metrics[a, main, metric]
            control = metrics[b, main, baseline_metric]
            joint = all(trials[k]["id_ok"] == "True" for k in (a, b))
            e = tags | dict(
                seed=seed,
                candidate=candidate,
                control=control,
                joint_id=joint,
                benefit=signs * (candidate - control),
                mild=signs * (metrics[a, mild, metric] - metrics[b, mild, baseline_metric]),
            )
            entries.append(e)
            individual.append(e)
        stats = paired([x["benefit"] for x in entries])
        base_mean = np.mean([x["control"] for x in entries])
        strong = stats["benefit"] >= (0.05 if task == "register" else 0.1 * base_mean)
        rows.append(
            tags
            | stats
            | dict(
                candidate=np.mean([x["candidate"] for x in entries]),
                control=base_mean,
                practical=strong,
                joint_id=sum(x["joint_id"] for x in entries),
                mild=np.mean([x["mild"] for x in entries]),
            )
        )
    primary = [r for r in rows if not r["task"].startswith("hold_")]
    if len(cfg["seeds"]) > 1 and all(r["attempt"] == "1" for r in trials.values()):
        holm(primary)
        for r in primary:
            r["passes_all"] = bool(
                r["p_holm"] < 0.05
                and r["joint_id"] == r["n"]
                and r["mild"] >= 0
                and r["practical"]
                and r["low"] > 0
            )
    for row in rows:
        if "p_holm" not in row:
            for field in ("p", "low", "high"):
                row.pop(field, None)
    return rows, individual


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["hybrid", "placement", "clock"])
    p.add_argument("report", type=Path)
    args = p.parse_args()
    main, all_seeds = analyze(args.kind, args.report)
    write_csv(args.report.parent / "contrasts.csv", main)
    write_csv(args.report.parent / "contrast_seeds.csv", all_seeds)
    print("contrasts", len(main), "paired observations", len(all_seeds))
