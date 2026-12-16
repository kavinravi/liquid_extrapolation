"""Paired tests on independently drawn cohorts and their original frozen networks."""

from itertools import combinations, product
import json
import math
from pathlib import Path
from statistics import fmean

from cohorts import MODELS, TASK, RULES, CONTROL, GROUP, OUTCOMES
from harness.plan import digest
from harness.storage import require
from scripts.cohort_weights import original
from scripts.compare import holm, write_csv
from scripts.early_contrasts import contrast, direction
from scripts.exposure_contrasts import rows
from scripts.held_summary import read
from scripts.sweep_summary import OUT
from shares import STUDIES
from study.run import file_hash

FIELDS = {
    (g, m): g + "_" + m
    for g, m in product(
        GROUP,
        (
            "early",
            "observed",
            *(r + "_" + k for r, k in product(RULES + CONTROL, OUTCOMES)),
        ),
    )
}
FIELDS.update({("id", m): "id_" + m for m in ("rmse", "zero")})


def weights(records, plan, receipt):
    entries = {}
    for (t, arm, s), r in records:
        m = t.removeprefix("share_") + "_" + arm
        if m not in MODELS:
            continue
        key = f"{t}/{s}/{arm}"
        require(
            key not in entries
            and r["study_id"] == receipt["study"]
            and r["status"] == "ok"
            and r["attempt"] == "1"
            and original(m) == (t, arm),
            "Invalid source trial",
        )
        entries[key] = [r["trial"], plan["checkpoints"][f"{TASK}/{s}/{m}"]]
    require(
        len(entries) == len(plan["checkpoints"]) == receipt["count"] == 256
        and len(set(plan["checkpoints"].values())) == 256
        and digest(entries) == receipt["sha256"],
        "Changed cohort weights",
    )


def collect():
    meta = json.loads((OUT / "cohort_weights.json").read_text())
    require(
        meta["source"] == file_hash(Path(__file__).with_name("cohort_weights.py")),
        "Unknown verifier",
    )
    data = {m: [] for m in MODELS}
    for source, seeds in STUDIES.items():
        tag = source[-1]
        name = "cohort_" + tag
        cfg, values = read(name, FIELDS)
        plan = json.loads((OUT / name / "plan.json").read_text())
        require(
            tuple(cfg["models"]) == MODELS
            and cfg["tasks"] == [TASK]
            and cfg["seeds"] == list(seeds)
            and cfg["eval_size"] == 256
            and cfg["case_seed"] is None
            and len(values) == 256,
            "Changed cohort evaluation",
        )
        weights(rows(OUT / source / "report/trials.csv"), plan, meta[tag])
        known = {}
        for s, m in product(seeds, MODELS):
            v = values[TASK, m, s]
            require(
                v["train_s"] == 0
                and v["ms"] > 0
                and v["passed"] == int(v["id_rmse"] < 0.5 * v["id_zero"]),
                "Unexpected fit or gate",
            )
            r = {k: v[k] for k in (*FIELDS.values(), "passed", "ms", "params")} | dict(
                additive=0.25, chance=0.5
            )
            for (g, k), field in FIELDS.items():
                if g == "id":
                    require(
                        math.isfinite(r[field]) and r[field] > 0, "Invalid ID error"
                    )
                else:
                    require(0 <= r[field] <= 1, "Invalid decision error")
                if k in ("observed", "zero") or k.startswith(("angle_", "common_")):
                    require(
                        known.setdefault((s, field), r[field]) == r[field],
                        "Targets differ across models",
                    )
            for g, rule in product(GROUP, RULES + CONTROL):
                prefix = g + "_" + rule + "_"
                early = r[g + ("_observed" if rule in CONTROL else "_early")]
                late = r[prefix + "late"]
                both = (r[prefix + "switch"] + r[prefix + "stable"]) / 2
                require(
                    max(early, late) <= both <= early + late, "Joint scores disagree"
                )
                if m.endswith("local_swiglu") and rule in RULES:
                    require(late == 0.5, "A local score observed the common input")
            data[m].append(r)
    return data


def hypotheses():
    for group in GROUP:
        g = group + "_"
        for a in MODELS:
            yield a, a, g + "early", "chance"
            for rule, k in product(RULES, OUTCOMES[:3]):
                col = g + rule + "_" + k
                yield a, a, col, "additive" if k == "late" else "chance"
                if rule != "ratio":
                    yield a, a, g + "ratio_" + k, col
            for rule, k in product(CONTROL, OUTCOMES[:3]):
                yield a, a, g + "ratio_" + k, g + rule + "_" + k
        for (a, b), k in product(
            combinations(MODELS, 2), ("early", *("ratio_" + m for m in OUTCOMES[:3]))
        ):
            yield a, b, g + k, g + k
        yield "reference", "reference", g + "observed", "chance"
        for rule, k in product(CONTROL, OUTCOMES[:3]):
            yield (
                "reference",
                "reference",
                g + rule + "_" + k,
                "additive" if k == "late" else "chance",
            )


def main():
    data = collect()
    panel = list(hypotheses())
    require(len(set(panel)) == len(panel) == 5635, "Changed cohort tests")
    data["reference"] = [r | dict(passed=1) for r in data[MODELS[0]]]
    tests = [contrast(data, *h) for h in panel]
    holm(tests)
    for r in tests:
        r["direction"] = direction(r)
    means = []
    for m in MODELS:
        a = data[m]
        means.append(
            dict(model=m, n=len(a))
            | {k: (sum if k == "passed" else fmean)(v[k] for v in a) for k in a[0]}
        )
    write_csv(OUT / "cohort_means.csv", means)
    write_csv(OUT / "cohort_contrasts.csv", tests)
    print(len(tests), sum(abs(r["direction"]) for r in tests))


if __name__ == "__main__":
    main()
