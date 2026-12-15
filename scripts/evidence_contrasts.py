"""Predeclared comparisons of updates, controllers and optimization on weak signals."""

import argparse
import json
from statistics import fmean

from harness.storage import require
from scripts.compare import effect, holm, write_csv
from scripts.conditional_contrasts import estimate, finish, passes
from scripts.exposure_contrasts import load, rows
from scripts.sweep_summary import OUT, index

NAME = "evidence_replication"
LATE = "innovation_replication"
FEATURE = "feature_replication"


def comparisons():
    for m in ("affine", "swiglu", "gru", "cfc", "delta"):
        yield "direct", "feedback", m
        yield "direct", "liquid", m
    for m in ("liquid", "flat", "linear", "bounded"):
        yield "direct", "feedback", m
    for m in ("table_feedback", "fast_feedback", "feedback"):
        yield "structure", "swiglu_feedback", m
    for p in ("swiglu", "table", "fast"):
        for r in ("bounded", "linear", "sum"):
            yield "update", p + "_feedback", p + "_" + r
    for p in ("swiglu", "gru", "cfc"):
        yield "controller", "liquid_feedback", p + "_feedback"
    for rule in ("feedback", "bounded", "linear", "sum"):
        yield "scale", "fast_" + rule, "table_" + rule


def placement():
    polygons = ("polygon_8", "polygon_32", "polygon_128")
    for kind in (
        "swiglu",
        "gru",
        "cfc",
        "delta",
        "affine",
        "liquid",
        "feedback",
        "linear",
        "bounded",
        "disk",
    ):
        early = "direct_disk" if kind == "disk" else kind
        late = "late_" + kind
        yield "placement", late, early
        if kind != "disk":
            yield "early", "direct_disk", early
        if kind != "feedback":
            yield "late", "late_feedback", late
    for model in polygons:
        yield "late", "late_feedback", model
    for model in ("late_linear", "late_bounded", *polygons):
        yield "geometry", "late_disk", model
    yield "geometry", "late_linear", "late_bounded"
    yield "geometry", "polygon_128", "polygon_32"
    yield "geometry", "polygon_32", "polygon_8"
    yield "structure", "swiglu_feedback", "late_feedback"
    for scale in ("0", "1"):
        yield "power", "late_feedback", "learn_" + scale
        yield "power", "late_feedback", "fixed_" + scale
        yield "power", "learn_" + scale, "fixed_" + scale


def learned(models):
    for arm in models:
        if arm != "stein_feedback":
            yield "stein", "stein_feedback", arm
    for arm in ("swiglu", "gru", "cfc", "affine", "liquid"):
        yield "early", "feedback", arm
    for arm in ("raw_table_feedback", "rotated_table_feedback", "stein_table_linear"):
        yield "table", "stein_table_feedback", arm
    for suffix in ("feedback", "linear", "table_feedback"):
        yield "rotation", "rotated_" + suffix, "raw_" + suffix
    for arm in ("raw_linear", "rotated_linear"):
        yield "linear", "stein_linear", arm
    yield "raw", "raw_feedback", "feedback"
    yield "raw", "raw_feedback", "raw_linear"
    yield "disk", "stein_disk", "stein_linear"
    yield "liquid", "stein_liquid", "stein_gru"


def pair(a, b):
    for k in ("weak", "mild", "id"):
        require(
            a[k + "_zero"] == b[k + "_zero"] and a[k + "_bayes_mse"] == b[k + "_bayes_mse"],
            "Data mismatch",
        )
    delta = {
        k: float(b[k]) - float(a[k])
        for k in ("weak", "mild", "id", "long", "coarse", "uneven", "weak_sign_mse")
    }
    return dict(
        candidate=float(a["weak"]),
        baseline=float(b["weak"]),
        zero=float(a["weak_zero"]),
        benefit=delta.pop("weak"),
        candidate_id=a["id_ok"] == "True",
        control_id=b["id_ok"] == "True",
        first=a["attempt"] == b["attempt"] == "1",
        **delta,
    )


def compute(data, cfg, name=NAME):
    seeds = cfg["seeds"]
    require(len(set(seeds)) == len(seeds) == 16 and len(cfg["tasks"]) == 4, "Changed panel")
    tests, pairs, gains = [], [], []
    groups = list(
        learned(cfg["models"])
        if name == FEATURE
        else placement()
        if name == LATE
        else comparisons()
    )
    for task in cfg["tasks"]:
        for kind, m, c in groups:
            tags = dict(task=task, category=kind, model=m, control=c)
            group = [tags | dict(seed=s) | pair(data[task, m, s], data[task, c, s]) for s in seeds]
            stat = estimate(group)
            for k in ("id", "long", "coarse", "uneven", "weak_sign_mse"):
                stat[k + "_benefit"] = fmean(r[k] for r in group)
            stat["exceeds_id"] = bool(stat["benefit"] > stat["id_benefit"])
            if name in (LATE, FEATURE):
                for r in group:
                    r["gain"] = r["benefit"] - r["id"]
                gain = effect([r["gain"] for r in group])
                gain["raw_p"] = gain["p"]
                if stat["qualified"] < 16:
                    gain["p"] = 1.0
                gains.append(gain)
            tests.append(tags | stat)
            pairs.extend(group)
    if name in (LATE, FEATURE):
        expected = 184 if name == LATE else 144
        require(len(tests) == len(gains) == expected, "Wrong family size")
        holm(tests + gains)
        for row, gain in zip(tests, gains, strict=True):
            row["passes"] = bool(passes(row))
            row.update({"gain_" + k: v for k, v in gain.items()})
            row["larger"] = bool(
                row["passes"]
                and gain["p_holm"] < 0.05
                and gain["benefit"] >= 0.01
                and gain["low"] > 0
            )
    else:
        finish(tests, 132)
    return tests, pairs


def run(name=NAME):
    planned = {NAME: 1600, LATE: 1792, FEATURE: 1280}[name]
    base = OUT / name
    report = base / "report"
    idx = index(report)
    require(
        idx["complete"] == idx["replayed"] == idx["planned"] == planned and idx["max_abs"] == 0,
        "Unverified trials",
    )
    cfg = json.loads((report / "study.json").read_text())["config"]
    trials = dict(rows(report / "trials.csv"))
    data = {}
    for key, row in load(OUT / (name + "_scores"), idx["id"]):
        require(
            key not in data
            and all(row[k] == trials[key][k] for k in ("trial", "id_ok", "attempt"))
            and abs(float(row["weak"]) - float(trials[key]["primary"])) < 1.0e-14,
            "Different trial",
        )
        data[key] = row
    require(trials.keys() == data.keys(), "Incomplete export")
    splits = ("weak", "mild", "long", "coarse", "uneven", "id")
    if name != FEATURE:
        splits += ("mirror",)
    endpoints = {(k, s) for k in data for s in splits}
    for key, r in rows(report / "metrics.csv"):
        if r["metric"] == "terminal":
            require(
                abs(float(data[key][r["split"]]) - float(r["value"])) < 1.0e-14,
                "Different endpoint",
            )
            endpoints.remove((key, r["split"]))
    require(not endpoints, "Incomplete endpoints")
    tests, pairs = compute(data, cfg, name)
    write_csv(base / "contrasts.csv", tests)
    write_csv(base / "contrast_seeds.csv", pairs)
    print(
        sum(t["passes"] for t in tests),
        "passed of",
        len(tests),
        "with",
        sum(t["qualified"] == 16 for t in tests),
        "eligible",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=(NAME, LATE, FEATURE), default=NAME, nargs="?")
    run(parser.parse_args().study)
