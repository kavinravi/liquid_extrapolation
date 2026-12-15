"""Same histories and test systems for each of the 182 two-letter comparisons."""

from itertools import permutations
import json
from statistics import fmean

from harness.storage import require
from scripts.compare import effect, holm, write_csv
from scripts.exchange_scores import CLOCKS
from scripts.exposure_contrasts import load, rows
from scripts.sweep_summary import OUT, index

TRUNKS = ("swiglu", "gru", "cfc", "affine", "liquid")
LEARNED = ("shared", *TRUNKS)
MODELS = ("fixed", "phase", *LEARNED, *("plain_" + m for m in TRUNKS))
STUDIES = dict(line="exchange_replication", soft="exchange_soft")


def original(m):
    return "state" if m in LEARNED else "common"


def layers():
    for m in TRUNKS:
        for c in ("plain_" + m, "fixed", "shared"):
            yield m, c
    yield "shared", "phase"
    yield "shared", "fixed"
    for p in ("", "plain_"):
        for m in TRUNKS[1:]:
            yield p + m, p + "swiglu"
        for m in ("cfc", "liquid"):
            yield p + m, p + "gru"


def comparisons():
    for m in MODELS:
        for a, b in [("mid", "end"), ("end", "nominal")]:
            yield "measurement", "state", (a, m, original(m)), (b, m, original(m))
    for m in LEARNED:
        for a, b in permutations(CLOCKS, 2):
            yield "clock", a, ("mid", m, a), ("mid", m, b)
    for a, b in layers():
        yield "layer", "state", ("mid", a, original(a)), ("mid", b, original(b))


def pair(a, b, world, s):
    zero = "large4_zero_" + world
    require(a[zero] == b[zero], "Different test targets")
    p, q = (float(r["large4_" + world]) for r in (a, b))
    return dict(
        seed=s,
        candidate=p,
        baseline=q,
        benefit=q - p,
        zero=float(a[zero]),
        mild=float(b["small4_" + world]) - float(a["small4_" + world]),
        qualified=a["id_ok"] == b["id_ok"] == "True" and a["attempt"] == b["attempt"] == "1",
    )


def passes(t):
    return (
        t["qualified"] == 16
        and t["p_holm"] <= 0.05
        and t["low"] > 0
        and t["wins"] >= 12
        and t["benefit"] >= max(0.01, 0.1 * t["baseline"])
        and t["candidate"] < t["zero"]
        and t["mild"] >= -0.005
    )


def panel(law, study):
    report = OUT / study / "report"
    summary = index(report)
    require(
        summary["complete"] == summary["planned"] == summary["replayed"] == 624
        and summary["max_abs"] == 0,
        "Unverified predictions",
    )
    cfg = json.loads((report / "study.json").read_text())["config"]
    trials = dict(rows(report / "trials.csv"))
    data = {}
    for key, r in load(OUT / (study + "_scores"), summary["id"]):
        task, m, s = key
        _, family, design = task.split("_")
        clock = r["clock"]
        idx = (design, m, clock, s)
        require(
            law == family
            and idx not in data
            and all(trials[key][k] == r[k] for k in ("trial", "id_ok", "attempt")),
            "Invalid pairing",
        )
        if clock == original(m):
            require(
                abs(float(trials[key]["primary"]) - float(r["large4_saved"])) < 1.0e-12,
                "Different primary",
            )
        data[idx] = r
    seeds = cfg["seeds"]
    require(
        len(set(seeds)) == 16
        and data.keys()
        == {
            (d, m, c, s)
            for s in seeds
            for d in ("nominal", "end", "mid")
            for m in MODELS
            for c in (CLOCKS if m in LEARNED else ("common",))
        },
        "Incomplete series",
    )
    return seeds, data


def main():
    tests = []
    pairs = []
    for law, study in STUDIES.items():
        seeds, data = panel(law, study)
        for kind, world, a, b in comparisons():
            tags = dict(
                law=law,
                kind=kind,
                world=world,
                design=a[0],
                model=a[1],
                clock=a[2],
                control_design=b[0],
                control=b[1],
                control_clock=b[2],
            )
            group = [pair(data[*a, s], data[*b, s], world, s) for s in seeds]
            pairs.extend(tags | r for r in group)
            stats = effect([r["benefit"] for r in group])
            stats.update(
                {k: fmean(r[k] for r in group) for k in ("candidate", "baseline", "mild", "zero")}
            )
            tests.append(tags | stats | dict(qualified=sum(r["qualified"] for r in group)))
    require(len(tests) == 182, "Different family size")
    holm(tests)
    for t in tests:
        t["passes"] = passes(t)
    for law, study in STUDIES.items():
        result = [t for t in tests if t["law"] == law]
        write_csv(OUT / study / "contrasts.csv", result)
        write_csv(OUT / study / "contrast_seeds.csv", [r for r in pairs if r["law"] == law])
        for kind in ("measurement", "clock", "layer"):
            subset = [t for t in result if t["kind"] == kind]
            print(study, kind, sum(t["passes"] for t in subset), "of", len(subset))


if __name__ == "__main__":
    main()
