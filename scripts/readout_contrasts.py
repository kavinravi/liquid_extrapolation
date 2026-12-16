"""Compare the 20 learned architectures and 10 recovery methods with the same late labels."""

import csv
import json
import math
from itertools import product
from statistics import fmean

from harness.storage import require
from readouts.models import CELLS, PHYSICAL
from scripts import orbit_contrasts as paired
from scripts.compare import write_csv
from scripts.readout_replication import PARENT, SEEDS
from scripts.readout_scores import SECTIONS, SPLITS, label
from scripts.readout_study import ITERATED, PILOT
from scripts.sweep_summary import OUT, index
from scripts.turn_contrasts import direction
from study.run import file_hash

LARGE = ("swiglu", "gru", "liquid", "cfc", "affine", "delta", "spiral", "standalone", *CELLS)
METHODS = LARGE + PHYSICAL + PILOT + tuple(label(m, i) for m in ITERATED for i in range(3))


def pairs():
    for other in LARGE:
        if other != "shear":
            yield "shear", other
    yield "liquid", "swiglu"
    yield "liquid", "gru"
    yield "cfc", "gru"
    anchors = ("shear", "swiglu", "gru", "liquid", "cfc")
    for other in (*PHYSICAL, *anchors):
        if other != "shear2":
            yield "shear2", other
    for other in (*PILOT, "shear2", *anchors, "discover_0"):
        if other != "discover":
            yield "discover", other


def compare(data, seeds, panels, methods, roster):
    require(set(data) == set(product(panels, methods, seeds)), "Incomplete readout comparison")
    require(len(roster) == len(set(map(frozenset, roster))), "Duplicate pairs")
    # The shared comparison code calls its primary and zero columns short and zero_short.
    # Supply Switch explicitly. The earlier-duration split remains a descriptive metric.
    source = {
        (panel, "switch", model, seed): r | dict(short=r["switch"], zero_short=r["zero_switch"])
        for (panel, model, seed), r in data.items()
    }
    tests, draws = paired.paired(
        ((panel, "switch", m, "switch", c) for panel, (m, c) in product(panels, roster)),
        source,
        seeds,
    )
    for r in tests:
        del r["passes"], r["larger"]
        r["direction"] = direction(r)
        r["excess"] = direction(r, "margin_")
        r["both"] = bool(r["direction"] and r["direction"] == r["excess"])
    n = len(panels) * len(roster)
    require(len(tests) == n and len(draws) == n * len(seeds), "Wrong number of comparisons")
    return tests, draws


def compute(data, seeds=SEEDS):
    roster = tuple(pairs())
    require(len(roster) == 42, "Wrong pairs")
    return compare(data, seeds, SECTIONS, METHODS, roster)


def read(parent, seeds):
    source = OUT / (parent + "_checks")
    manifest = json.loads((source / "manifest.json").read_text())
    info = index(OUT / parent / "report")
    require(
        info["id"] == manifest["study"]
        and info["planned"] == info["complete"] == info["replayed"] == 200 * len(seeds)
        and info["max_abs"] == 0
        and file_hash(OUT / parent / "replay.json") == manifest["replay"]
        and all(
            file_hash(source / f) == manifest["files"][f] for f in ("checks.csv", "scores.csv")
        ),
        "Mismatched readout study",
    )
    with (source / "checks.csv").open() as f:
        checked = list(csv.DictReader(f))
        require(
            sorted((int(r["seed"]), r["model"]) for r in checked)
            == sorted(product(seeds, LARGE + PHYSICAL)),
            "Missing Blind checks",
        )
    data = {}
    metrics = [p + s for s in SPLITS for p in ("", "floor_", "excess_", "zero_")]
    with (source / "scores.csv").open() as f:
        for r in csv.DictReader(f):
            key = (r["panel"], r["model"], int(r["seed"]))
            require(
                key not in data
                and int(r["worlds"]) == len(SECTIONS[key[0]])
                and 0 <= int(r["passes"]) <= int(r["worlds"])
                and (r["passes"] == r["worlds"]) == (r["id_ok"] == "True"),
                "Unknown qualification",
            )
            d = {k: float(r[k]) for k in metrics}
            require(all(0 <= v < math.inf for v in d.values()), "Invalid reading")
            for k in SPLITS:
                require(
                    math.isclose(
                        d[k],
                        math.hypot(d["floor_" + k], d["excess_" + k]),
                        rel_tol=5e-13,
                        abs_tol=1e-14,
                    )
                    and (key[0] == "blind" or d["floor_" + k] == 0),
                    "Inconsistent floor",
                )
            data[key] = d | dict(id_ok=r["id_ok"] == "True", first=r["first"] == "True")
    require(set(data) == set(product(SECTIONS, METHODS, seeds)), "Missing readout case")
    means = []
    for panel, m in product(SECTIONS, METHODS):
        group = [data[panel, m, s] for s in seeds]
        means.append(
            dict(
                panel=panel,
                model=m,
                n=len(group),
                qualified=sum(d["id_ok"] and d["first"] for d in group),
                **{k: fmean(d[k] for d in group) for k in metrics},
            )
        )
    write_csv(source / "means.csv", means)
    return data


if __name__ == "__main__":
    read("readout_pilot", (50991,))
    tests, draws = compute(read(PARENT, SEEDS))
    write_csv(OUT / PARENT / "contrasts.csv", tests)
    write_csv(OUT / PARENT / "contrast_seeds.csv", draws)
    print(
        len(tests),
        len(draws),
        sum(r["qualified"] == 24 for r in tests),
        [sum(r["direction"] == i for r in tests) for i in (-1, 0, 1)],
        sum(r["both"] for r in tests),
    )
