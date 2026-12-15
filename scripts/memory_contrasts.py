"""Paired tests for memory and recurrent dynamics on the second and third release."""

import argparse
import json
from statistics import fmean

from harness.storage import require
from scripts.compare import effect, holm, write_csv
from scripts.exposure_contrasts import load, rows
from scripts.sweep_summary import OUT, index

ROUTING = {
    "projected_single": [
        "soft_single",
        "sharp_single",
        "projected_single_input",
        "projected_single_scan",
    ],
    "projected_basis": [
        "soft_basis",
        "sharp_basis",
        "projected_basis_input",
        "projected_basis_scan",
        "projected_single",
        "projected_flex",
        "projected_rational",
        "projected_warp",
        "projected_gru",
        "projected_liquid",
        "projected_swiglu",
        "projected_hybrid",
    ],
    "projected_hybrid": [
        "projected_hybrid_input",
        "projected_hybrid_scan",
        "projected_swiglu",
        "projected_gru",
        "projected_liquid",
    ],
    "projected_warp": ["soft_warp"],
}
DISPLACEMENT = {
    "centered_single": ["soft_single", "projected_single", "centered_single_scan"],
    "centered_basis": [
        "projected_basis",
        "soft_basis",
        "sharp_basis",
        "centered_basis_input",
        "centered_basis_scan",
        "centered_single",
        "centered_gru",
        "centered_hybrid",
    ],
    "centered_damped": ["centered_single", "soft_damped", "centered_damped_scan", "centered_basis"],
    "centered_hybrid": [
        "centered_hybrid_input",
        "centered_hybrid_scan",
        "centered_swiglu",
        "centered_gru",
        "centered_liquid",
    ],
    "projected_single": ["soft_single"],
    "projected_basis": ["soft_basis"],
}


def add_zero(data, scores):
    for key, r in scores:
        t = data[key]
        require(
            "zero" not in t
            and all(r[k] == t[k] for k in ("attempt", "trial", "id_ok"))
            and abs(float(r["third"]) - float(t["primary"])) < 1e-12,
            "Different displacement fit",
        )
        t["zero"] = float(r["zero_third"])
    require(all("zero" in t for t in data.values()), "Missing terminal zero")


def compute(data, cfg, displacement):
    family = DISPLACEMENT if displacement else ROUTING
    seeds = cfg["seeds"]
    tests, pairs = [], []
    require(
        len(seeds) == len(set(seeds)) == 16 and len(cfg["tasks"]) == (3 if displacement else 7),
        "Invalid draw",
    )
    require(
        data.keys() == {(t, m, s) for t in cfg["tasks"] for m in cfg["models"] for s in seeds},
        "Incomplete panel",
    )
    for task in cfg["tasks"]:
        for model, controls in family.items():
            for control in controls:
                tags = dict(task=task, model=model, control=control)
                group = []
                for s in seeds:
                    a, b = data[task, model, s], data[task, control, s]
                    item = tags | dict(
                        seed=s,
                        candidate=a["main"],
                        baseline=b["main"],
                        benefit=b["main"] - a["main"],
                        mild=b["mild"] - a["mild"],
                        candidate_id=a["id_ok"] == "True",
                        control_id=b["id_ok"] == "True",
                        first=a["attempt"] == b["attempt"] == "1",
                    )
                    if displacement:
                        require(a["zero"] == b["zero"], "Different evaluation labels")
                        item["zero"] = a["zero"]
                    group.append(item)
                pairs.extend(group)
                stats = effect([r["benefit"] for r in group])
                for k in ("candidate", "baseline", "mild"):
                    stats[k] = fmean(r[k] for r in group)
                if displacement:
                    stats["zero"] = fmean(r["zero"] for r in group)
                stats["qualified"] = sum(
                    r["candidate_id"] and r["control_id"] and r["first"] for r in group
                )
                stats["raw_p"] = stats["p"]
                if stats["qualified"] < 16:
                    stats["p"] = 1.0
                tests.append(tags | stats)
    require(len(tests) == 22 * len(cfg["tasks"]), "Changed family")
    holm(tests)
    for r in tests:
        r["passes"] = bool(
            r["qualified"] == 16
            and r["low"] > 0
            and r["p_holm"] < 0.05
            and r["benefit"] >= max(0.01, 0.1 * r["baseline"])
            and r["mild"] >= 0
            and (not displacement or r["candidate"] < r["zero"])
        )
    return tests, pairs


def analyze(displacement):
    root = OUT / ("displacement_replication" if displacement else "routing_replication")
    report = root / "report"
    summary = index(report)
    require(
        summary["planned"] == summary["complete"] == summary["replayed"]
        and summary["max_abs"] == 0,
        "Unverified predictions",
    )
    cfg = json.loads((report / "study.json").read_text())["config"]
    data = dict(rows(report / "trials.csv"))
    fields = (
        {"third": "main", "third_mild": "mild"}
        if displacement
        else {"change": "main", "change16": "mild"}
    )
    for key, r in rows(report / "metrics.csv"):
        if r["metric"] == "terminal" and r["split"] in fields:
            field = fields[r["split"]]
            require(field not in data[key], "Duplicate terminal metric")
            data[key][field] = float(r["value"])
    require(
        all(t["main"] == float(t["primary"]) for t in data.values()), "Different primary endpoint"
    )
    if displacement:
        add_zero(data, load(OUT / "displacement_replication_scores", summary["id"]))
    tests, pairs = compute(data, cfg, displacement)
    write_csv(root / "contrasts.csv", tests)
    write_csv(root / "contrast_seeds.csv", pairs)
    for task in cfg["tasks"]:
        group = [t for t in tests if t["task"] == task]
        print(
            task,
            sum(t["passes"] for t in group),
            "passed out of",
            len(group),
            "with",
            sum(t["qualified"] == 16 for t in group),
            "eligible",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--displacement", action="store_true")
    analyze(parser.parse_args().displacement)
