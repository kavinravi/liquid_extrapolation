"""Compare training designs, losses and recurrent layers on the paired jump study."""

import json
from statistics import fmean

from alignment import FIELDS, POLICIES
from harness.storage import require
from scripts.compare import effect, holm, write_csv
from scripts.exposure_contrasts import rows
from scripts.sweep_summary import OUT, index


def comparisons(models):
    for law in FIELDS:
        for model in models:
            for base in ("uniform", "hold"):
                yield "order", law, "reverse", model, base, model
        if law != "edge":
            for cell in ("diag", "abs", "cubic"):
                for obj in ("pair", "scan"):
                    yield (
                        "loss",
                        law,
                        "uniform",
                        f"event_{cell}_{obj}",
                        "uniform",
                        f"event_{cell}_roll",
                    )
        for m in ("hybrid_diag", "token_swiglu", "token_gru"):
            yield "layer", law, "reverse", "hybrid_feedback", "reverse", m
        for view, obj in (
            ("point", "roll"),
            ("event", "roll"),
            ("event", "pair"),
            ("event", "scan"),
        ):
            for cell in ("abs", "cubic"):
                yield (
                    "layer",
                    law,
                    "reverse",
                    f"{view}_{cell}_{obj}",
                    "reverse",
                    f"{view}_diag_{obj}",
                )


def compute(data, models, seeds):
    require(len(seeds) == len(set(seeds)) == 16 and len(models) == 18, "Unexpected panel")
    require(
        data.keys()
        == {
            (f"align_{law}_{pol}", m, s)
            for law in FIELDS
            for pol in POLICIES
            for m in models
            for s in seeds
        },
        "Incomplete panel",
    )
    tests, pairs = [], []
    for family, law, policy, model, base, control in comparisons(models):
        key = "four" if family == "loss" else "jump"
        tags = dict(
            family=family,
            law=law,
            policy=policy,
            model=model,
            base=base,
            control=control,
            split=key,
        )
        group = []
        for s in seeds:
            a, b = (data[f"align_{law}_{p}", m, s] for p, m in ((policy, model), (base, control)))
            item = tags | dict(
                seed=s,
                candidate=a[key],
                baseline=b[key],
                benefit=b[key] - a[key],
                candidate_id=a["id_ok"] == "True",
                control_id=b["id_ok"] == "True",
                first=a["attempt"] == b["attempt"] == "1",
            )
            item.update(
                {k: b[k] - a[k] for k in ("id", "jump", "short", "inner", "vary", "faster", "four")}
            )
            group.append(item)
        pairs.extend(group)
        stats = effect([r["benefit"] for r in group])
        stats["qualified"] = sum(
            r["candidate_id"] and r["control_id"] and r["first"] for r in group
        )
        stats["raw_p"] = stats["p"]
        if stats["qualified"] < 16:
            stats["p"] = 1.0
        for k in (
            "candidate",
            "baseline",
            "id",
            "jump",
            "short",
            "inner",
            "vary",
            "faster",
            "four",
        ):
            stats[k] = fmean(r[k] for r in group)
        tests.append(tags | stats)
    for family, n in (("order", 180), ("loss", 24), ("layer", 55)):
        chosen = [r for r in tests if r["family"] == family]
        require(len(chosen) == n, "Changed family")
        holm(chosen)
        for r in chosen:
            r["passes"] = bool(
                r["qualified"] == 16
                and r["low"] > 0
                and r["p_holm"] < 0.05
                and r["benefit"] >= max(0.00025 if family == "loss" else 0.001, 0.1 * r["baseline"])
                and (family == "loss" or r["short"] >= 0)
            )
    return tests, pairs


def analyze():
    root = OUT / "alignment"
    report = root / "report"
    check = index(report)
    require(
        check["replayed"] == check["complete"] == 4320 and check["max_abs"] == 0,
        "Unverified predictions",
    )
    cfg = json.loads((report / "study.json").read_text())["config"]
    data = dict(rows(report / "trials.csv"))
    for key, metric in rows(report / "metrics.csv"):
        split = metric["split"]
        if metric["metric"] == ("rmse" if split in ("four", "id") else "terminal"):
            require(split not in data[key], "Duplicate metric")
            data[key][split] = float(metric["value"])
    require(all(float(r["primary"]) == r["jump"] for r in data.values()), "Different jump target")
    tests, pairs = compute(data, cfg["models"], cfg["seeds"])
    write_csv(root / "contrasts.csv", tests)
    write_csv(root / "contrast_seeds.csv", pairs)
    for family in ("order", "loss", "layer"):
        selected = [r for r in tests if r["family"] == family]
        print(family, sum(r["passes"] for r in selected), "of", len(selected), "passed")


if __name__ == "__main__":
    analyze()
