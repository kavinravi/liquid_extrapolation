"""Matched shifts of the forecast length and control strength."""

import json
from itertools import product
from statistics import fmean

from harness.storage import require
from mixing import AMPLITUDES, LENGTHS
from mixing.models import GENERIC, MODELS, STRUCTURED
from scripts import planar_contrasts as pc
from scripts.compare import holm, write_csv
from scripts.orbit_contrasts import statistics
from scripts.sweep_summary import OUT
from scripts.turn_contrasts import direction

SEEDS = tuple(range(59101, 59133))
METRICS = tuple(
    p + k for k in (*LENGTHS, "halves", "fine", "other", "joint") for p in ("", "zero_")
) + ("consistency",)
OUTCOMES = (
    "mixed",
    "margin",
    "eight",
    "m32",
    "m64",
    "m96",
    "other",
    "joint",
    "fine",
    "consistency",
)


def read(name, seeds):
    groups = {k: (k,) for k in AMPLITUDES}
    diagnostics = {}
    for path in sorted((OUT / name).glob("replay-*.json")):
        for item in json.loads(path.read_text())["mixing_failures"]:
            task, seed, kind = item["key"].split("/")
            diagnostics[task, kind, int(seed)] = item["metrics"]
    scores = pc.load(
        OUT / name,
        seeds,
        models=MODELS,
        tasks=groups,
        prefix="mixing_",
        metrics=METRICS,
        primary="mixed",
        diagnostics=diagnostics,
    )
    return pc.panels(scores, MODELS, seeds, groups=groups, metrics=METRICS)


def pairs():
    for k in GENERIC:
        if k != "liquid":
            yield "liquid", k
    yield "shear", "translation"
    for k in STRUCTURED:
        if k != "tied":
            yield "tied", k
    yield "field", "static"
    yield "substeps", "tangent"
    for m, c in product(("tied", "field"), ("swiglu", "liquid", "gru", "shear")):
        yield m, c


def compare(data, seeds, panels, choices, metrics, primary):
    tests, draws = [], []
    for panel, (m, c) in product(panels, choices):
        tag = dict(panel=panel, model=m, control=c)
        start = len(draws)
        for s in seeds:
            a, b = data[panel, m, s], data[panel, c, s]
            good = all(r["first"] and r["id_ok"] for r in (a, b))
            diff = {k: b[k] - a[k] for k in metrics if k != "margin"}
            if "margin" in metrics:
                diff["margin"] = diff[primary] - (b["id"] - a["id"])
            draws.append(tag | dict(seed=s, qualified=good, **diff))
        group = draws[start:]
        for k in metrics:
            r = statistics([d[k] for d in group], sum(d["qualified"] for d in group))
            if k != "margin":
                r.update(
                    candidate=fmean(data[panel, m, s][k] for s in seeds),
                    baseline=fmean(data[panel, c, s][k] for s in seeds),
                )
            tests.append(tag | dict(metric=k) | r)
    return tests, draws


def decide(tests, primary):
    holm(tests)
    signs = {}
    for r in tests:
        key = r["panel"], r["model"], r["control"]
        if r["metric"] == "margin":
            r["direction"] = direction({"margin_" + k: v for k, v in r.items()}, "margin_")
            r["both"] = bool(r["direction"] and r["direction"] == signs[key])
        else:
            r["direction"] = direction(r)
            if r["metric"] == primary:
                signs[key] = r["direction"]


def compute(data, seeds=SEEDS):
    choices = list(pairs())
    require(len(set(map(frozenset, choices))) == len(choices) == 27, "Wrong pairs")
    require(set(data) == set(product(AMPLITUDES, MODELS, seeds)), "Incomplete study")
    for s, amp in product(seeds, AMPLITUDES):
        for k in METRICS:
            if k.startswith("zero_"):
                require(len({data[amp, m, s][k] for m in MODELS}) == 1, "Target mismatch")
        other = "mild" if amp == "strong" else "strong"
        for k, t in (("other", "id"), ("joint", "mixed")):
            require(
                data[amp, "tied", s]["zero_" + k] == data[other, "tied", s]["zero_" + t],
                "Unpaired shifts",
            )
    tests, draws = compare(data, seeds, AMPLITUDES, choices, OUTCOMES, "mixed")
    require(len(tests) == 540, "Wrong test family")
    decide(tests, "mixed")
    return tests, draws


if __name__ == "__main__":
    for name, seeds in (("mixing_pilot", (59091,)), ("mixing_replication", SEEDS)):
        data, means = read(name, seeds)
        write_csv(OUT / name / "means.csv", means)
    tests, draws = compute(data)
    write_csv(OUT / name / "contrasts.csv", tests)
    write_csv(OUT / name / "contrast_seeds.csv", draws)
    print(len(tests), sum(bool(r["direction"]) for r in tests))
