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
HARMONIC = "harmonic_replication"
SIGNED = "signed_replication"
PLANNED = {NAME: 1600, LATE: 1792, FEATURE: 1280, HARMONIC: 1024, SIGNED: 2496}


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


def harmonic(models):
    for arm in models:
        if arm != "cosine":
            yield "cosine", "cosine", arm
    for arm in ("stein_table_feedback", "large_raw", "free_large"):
        yield "large", "large_stein", arm
    for arm in ("raw_table_feedback", "free_stein", "stein_feedback"):
        yield "stein", "stein_table_feedback", arm
    for arm in ("late_large", "stein_feedback", "raw_feedback"):
        yield "late", "late_cosine", arm
    for arm in ("stein_feedback", "raw_feedback"):
        yield "late", "late_large", arm
    yield "scale", "large_raw", "raw_table_feedback"
    yield "scale", "free_large", "free_stein"
    for arm in ("linear_cosine", "stein_table_feedback"):
        yield "fixed", "fixed_cosine", arm


def signed(models):
    for arm in models:
        if arm != "pivot":
            yield "pivot", "pivot", arm
    for arm in (
        "late_linear",
        "late_disk",
        "late_liquid",
        "late_gru",
        "late_fixed",
        "feedback",
        "swiglu",
    ):
        yield "late", "late_feedback", arm
    yield "late", "late_liquid", "late_gru"
    yield "early", "liquid", "gru"
    for arm in ("liquid", "gru", "swiglu"):
        yield "early", "feedback", arm
    for arm in ("linear", "soft", "strong", "learn", "fixed", "high"):
        yield "scalar", "scalar", arm
    for arm in ("fast", "fast_high", "fast_fixed"):
        yield "fast", "fast_pivot", arm
    for arm in ("scalar", "high", "fixed"):
        yield "speed", "fast" if arm == "scalar" else "fast_" + arm, arm
    for arm in ("pivot_soft", "pivot_linear"):
        yield "learn", "pivot_learn", arm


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
    require(
        len(set(seeds)) == len(seeds) == 16 and len(cfg["tasks"]) == (6 if name == SIGNED else 4),
        "Changed panel",
    )
    tests, pairs, gains = [], [], []
    groups = list(
        {
            NAME: comparisons(),
            LATE: placement(),
            FEATURE: learned(cfg["models"]),
            HARMONIC: harmonic(cfg["models"]),
            SIGNED: signed(cfg["models"]),
        }[name]
    )
    for task in cfg["tasks"]:
        for kind, m, c in groups:
            tags = dict(task=task, category=kind, model=m, control=c)
            group = []
            for s in seeds:
                a, b = data.get((task, m, s)), data.get((task, c, s))
                if a is None or b is None:
                    require(name == HARMONIC, "Unexpected missing fit")
                    pairs.append(
                        tags | dict(seed=s, candidate_failed=a is None, control_failed=b is None)
                    )
                    continue
                group.append(tags | dict(seed=s) | pair(a, b))
            stat = estimate(group)
            for k in ("id", "long", "coarse", "uneven", "weak_sign_mse"):
                stat[k + "_benefit"] = fmean(r[k] for r in group)
            stat["exceeds_id"] = bool(stat["benefit"] > stat["id_benefit"])
            if name != NAME:
                for r in group:
                    r["gain"] = r["benefit"] - r["id"]
                gain = effect([r["gain"] for r in group])
                gain["raw_p"] = gain["p"]
                if stat["qualified"] < 16:
                    gain["p"] = 1.0
                gains.append(gain)
            tests.append(tags | stat)
            pairs.extend(group)
    if name != NAME:
        expected = {LATE: 184, FEATURE: 144, HARMONIC: 120, SIGNED: 306}[name]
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


def verified(name, planned):
    base = OUT / name
    report = base / "report"
    idx = index(report)
    failures = idx["failures_reproduced"] if name == HARMONIC else 0
    require(
        idx["complete"] == idx["replayed"] == planned - failures
        and idx["planned"] == planned
        and idx["max_abs"] == 0,
        "Unverified trials",
    )
    cfg = json.loads((report / "study.json").read_text())["config"]
    trials = dict(rows(report / "trials.csv"))
    if name == HARMONIC:
        recorded = json.loads((OUT / (name + "_scores") / "manifest.json").read_text())
        bad = {
            f"{task}/{seed}/{m}" for (task, m, seed), r in trials.items() if r["status"] == "failed"
        }
        require(set(recorded["failed"]) == bad and len(bad) == failures, "Different exclusions")
        trials = {k: v for k, v in trials.items() if v["status"] == "ok"}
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
    if name in (NAME, LATE):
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
    return cfg, data


def run(name=NAME):
    cfg, data = verified(name, PLANNED[name])
    base = OUT / name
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
    parser.add_argument("study", choices=tuple(PLANNED), default=NAME, nargs="?")
    run(parser.parse_args().study)
