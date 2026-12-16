"""Paired evaluation of scalar interactions and deployment under sensor recalibration."""

from statistics import fmean

from harness.storage import require
from scripts.compare import effect, holm, write_csv
from scripts.conditional_contrasts import estimate, passes
from scripts.evidence_contrasts import pair, verified
from scripts.sweep_summary import OUT

NAME = "interaction_replication"


def inventory(task, models):
    for arm in models:
        if arm == "series8":
            continue
        if task == "feature_single" and arm == "full8":
            yield "full8", "series8"
        else:
            yield "series8", arm
    for arm in ("cosine", "swiglu"):
        yield "full8", arm
    for arm in ("late8_linear", "late8_liquid", "late8_gru", "feedback", "swiglu"):
        yield "late8_feedback", arm
    yield "late8_liquid", "late8_gru"


def changed(row, method):
    return (
        row
        | {k: row[k + "_" + method] for k in ("weak", "mild")}
        | dict(weak_sign_mse=row["weak_" + method + "_sign_mse"])
    )


def compute(data, cfg):
    groups = []
    require(len(cfg["seeds"]) == len(set(cfg["seeds"])) == 16, "Changed seeds")
    seeds = cfg["seeds"]
    tests, paired, gains = [], [], []
    for task in cfg["tasks"]:
        for m, c in inventory(task, cfg["models"]):
            groups.append((task, m, c, "canonical", None, None))
            groups.append((task, m, c, "recalibrated", "rank4", "rank4"))
        for m in cfg["models"]:
            for control in ("raw4", "pooled", "arrival"):
                groups.append((task, m, m, "within", "rank4", control))
    for task, m, c, kind, left, right in groups:
        tag = dict(
            task=task,
            category=kind,
            model=m,
            control=c,
            input=left or "original",
            other=right or "original",
        )
        block = []
        for seed in seeds:
            a, b = data[task, m, seed], data[task, c, seed]
            if left:
                a, b = changed(a, left), changed(b, right)
            block.append(tag | dict(seed=seed) | pair(a, b))
        row = estimate(block)
        row.update(
            id_benefit=fmean(p["id"] for p in block),
            sign_benefit=fmean(p["weak_sign_mse"] for p in block),
        )
        if not left:
            for p in block:
                p["gain"] = p["benefit"] - p["id"]
            gain = effect([p["gain"] for p in block])
            gain["raw_p"] = gain["p"]
            if row["qualified"] < 16:
                gain["p"] = 1.0
            gains.append(gain)
        tests.append(tag | row)
        paired.extend(block)
    require(len(tests) == 296 and len(gains) == 76 and len(paired) == 4736, "Changed family")
    holm(tests + gains)
    for row in tests:
        row["passes"] = bool(passes(row))
    primary = [r for r in tests if r["category"] == "canonical"]
    for r, g in zip(primary, gains, strict=True):
        r.update({"gain_" + k: v for k, v in g.items()})
        r["larger"] = bool(
            r["passes"] and g["p_holm"] < 0.05 and g["benefit"] >= 0.01 and g["low"] > 0
        )
    return tests, paired


def run():
    cfg, data = verified(NAME, 768)
    tests, paired = compute(data, cfg)
    write_csv(OUT / NAME / "contrasts.csv", tests)
    write_csv(OUT / NAME / "contrast_seeds.csv", paired)
    for kind in ("canonical", "recalibrated", "within"):
        records = [r for r in tests if r["category"] == kind]
        print(
            kind,
            sum(r["passes"] for r in records),
            "wins,",
            sum(r["qualified"] == 16 for r in records),
            "eligible of",
            len(records),
        )


if __name__ == "__main__":
    run()
