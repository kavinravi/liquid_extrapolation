"""Ten fixed comparisons of aligned reversals with unchanged and held histories."""

import csv
import json
import math
from statistics import fmean

from harness.storage import require
from reversals import FIELDS, POLICIES
from scripts.compare import effect, holm, write_csv
from scripts.sweep_summary import OUT
from study.run import file_hash


def compare(rows, seeds):
    require(len(seeds) == len(set(seeds)) == 16, "Expected 16 histories per combination")
    expected = {
        (law, p, n, s) for law in FIELDS for p in POLICIES for n in (1024, 24576) for s in seeds
    }
    table = {}
    for r in rows:
        key = r["law"], r["policy"], int(r["histories"]), int(r["seed"])
        require(key in expected, "Unexpected or repeated result")
        expected.remove(key)
        if r["status"] == "ok":
            require(
                all(0 <= float(r[k]) < math.inf for k in ("tracer_1024", "tracer_128", "id")),
                "Invalid error",
            )
        else:
            require(r["status"] == "failed" and r["failure"], "Unreported failure")
        table[key] = r
    require(not expected, "Incomplete study")
    tests, pairs = [], []
    for law in FIELDS:
        for control in ("uniform", "hold"):
            tags = dict(law=law, control=control)
            group = []
            for seed in seeds:
                a, b = (table[law, p, 24576, seed] for p in ("reverse", control))
                require(a["source"] == b["source"], "Unpaired source commands")
                ok = a["status"] == b["status"] == "ok"
                good = ok and a["id_ok"] == b["id_ok"] == "True"
                r = dict(**tags, seed=seed, complete=ok, eligible=good)
                if ok:
                    x, y = float(a["tracer_1024"]), float(b["tracer_1024"])
                    r.update(
                        score=x,
                        base=y,
                        benefit=y - x,
                        mild=float(b["tracer_128"]) - float(a["tracer_128"]),
                    )
                group.append(r)
            pairs.extend(group)
            n = sum(r["eligible"] for r in group)
            result = dict(**tags, qualified=n, p=1.0)
            if all(r["complete"] for r in group):
                result.update(effect([r["benefit"] for r in group]))
                result.update({k: fmean(r[k] for r in group) for k in ("score", "base", "mild")})
                result["raw_p"] = result["p"]
                if n < 16:
                    result["p"] = 1.0
            tests.append(result)
    holm(tests)
    for r in tests:
        r["passes"] = bool(
            r["qualified"] == 16
            and r["p_holm"] < 0.05
            and r["low"] > 0
            and r["mild"] >= 0
            and r["benefit"] >= max(0.001, 0.1 * r["base"])
        )
    return tests, pairs


if __name__ == "__main__":
    folder = OUT / "rearrangement"
    meta = json.loads((folder / "manifest.json").read_text())
    plan = json.loads((OUT / "exposure_replication/plan.json").read_text())
    source = folder / "scores.csv"
    require(
        meta["study"] == plan["identity"] and meta["files"][source.name] == file_hash(source),
        "Unverified scores",
    )
    with source.open() as f:
        tests, pairs = compare(csv.DictReader(f), plan["config"]["seeds"])
    write_csv(folder / "contrasts.csv", tests)
    write_csv(folder / "pairs.csv", pairs)
    print(sum(r["passes"] for r in tests), "of", len(tests), "passed")
